// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "engine.h"
#include "../logging.h"
#include "../search.h"
#include "../constrained_logits_processor.h"
#include "../models/preprocessing/genai_tokenizer.h"
#include "../models/preprocessing/multi_modal_processor.h"
#include "../models/preprocessing/processor.h"
#include "../models/cpu_embedding.h"
#include "../models/env_utils.h"
#include "../stop_string_controller.h"
#include "../stop_string_matcher.h"
#include "decoders/varlen_decoder_io.h"
#include "backend_factory.h"

#include <exception>
#include <limits>
#include <new>

namespace Generators {

static_assert(kMaxDraftTokensPerStep < kSpeculativeAcceptanceLengthBins);

namespace {

// A throwing decode/copy must fence queued work before its local tensor owners unwind.
struct MtpFailureFence {
  DeviceInterface* device;
  std::exception_ptr& error;
  int exceptions{std::uncaught_exceptions()};
  ~MtpFailureFence() noexcept {
    if (std::uncaught_exceptions() <= exceptions) return;
    try {
      device->Synchronize();
    } catch (...) {
      if (!error) error = std::current_exception();
    }
  }
};

constexpr size_t kFatalEventOverhead = 2;

// Byte offsets in the engine's exchange: the drafter's lattice at 0, then what a gated step reads.
constexpr size_t kExchangeLatticeBytes = size_t{256} << 10;
constexpr size_t kExchangeInputIds = kExchangeLatticeBytes;
constexpr size_t kExchangeParentIds = kExchangeInputIds + 1024 * sizeof(int64_t);
constexpr size_t kExchangeBytes = kExchangeParentIds + 1024 * sizeof(int32_t);

constexpr size_t kMtpFailureDisableThreshold = 3;
constexpr size_t kDflash2FailureDisableThreshold = 3;

struct MtpRollbackError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class PrefixAdoptionGuard {
 public:
  explicit PrefixAdoptionGuard(StepPlan& plan) : plan_{plan} {}
  PrefixAdoptionGuard(const PrefixAdoptionGuard&) = delete;
  PrefixAdoptionGuard& operator=(const PrefixAdoptionGuard&) = delete;
  ~PrefixAdoptionGuard() {
    if (!committed_) {
      for (const auto& entry : plan_.requests) {
        entry.request->RollbackPrefixAdoption();
      }
    }
  }

  void Commit() noexcept {
    for (const auto& entry : plan_.requests) {
      entry.request->CommitPrefixAdoption();
    }
    committed_ = true;
  }

 private:
  StepPlan& plan_;
  bool committed_{};
};

std::string AddExceptionCause(std::string message, std::exception_ptr error) {
  if (!error) {
    return message;
  }
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& cause) {
    message += " Cause: ";
    message += cause.what();
  } catch (...) {
    message += " Cause: non-standard exception.";
  }
  return message;
}

bool IsEngineStepErrorForOutcome(
    const std::exception_ptr& error,
    StepOutcomeKind outcome) noexcept {
  if (!error) {
    return false;
  }
  try {
    std::rethrow_exception(error);
  } catch (const EngineStepError& step_error) {
    return step_error.Outcome().kind == outcome;
  } catch (...) {
    return false;
  }
}

std::exception_ptr MakeEngineStepError(
    StepOutcome outcome,
    std::string message) {
  return std::make_exception_ptr(
      EngineStepError{outcome, std::move(message)});
}

std::exception_ptr MakeFatalFallbackError(StepOutcomeKind outcome) {
  auto fallback = MakeEngineStepError(
      {outcome, 0, nullptr},
      "The Engine encountered a fatal failure, and the underlying exception could not be recorded.");
  if (!IsEngineStepErrorForOutcome(fallback, outcome)) {
    if (!fallback) {
      throw std::bad_exception{};
    }
    std::rethrow_exception(fallback);
  }
  return fallback;
}

std::vector<int32_t> GreedyTokens(
    const std::shared_ptr<DecoderOnly_Model>& model,
    std::vector<DeviceSpan<float>>& logits) {
  std::vector<int32_t> tokens(logits.size());
  auto device_tokens = model->p_device_->Allocate<int32_t>(logits.size());
  (void)device_tokens.CpuSpan();
  bool device_argmax = true;
  for (size_t i = 0; i < logits.size(); ++i) {
    device_argmax &= model->p_device_->ArgMaxDevice(
        logits[i].Span().data(), Ort::TypeToTensorType<float>, 1,
        model->config_->model.vocab_size, device_tokens.subspan(i, 1));
  }
  if (device_argmax) {
    device_tokens.CopyDeviceToCpu();
    std::copy(device_tokens.CpuSpan().begin(), device_tokens.CpuSpan().end(),
              tokens.begin());
    return tokens;
  }

  for (size_t i = 0; i < logits.size(); ++i) {
    if (!model->p_device_->ArgMax(
            logits[i].Span().data(), Ort::TypeToTensorType<float>, 1,
            model->config_->model.vocab_size, &tokens[i])) {
      const auto values = logits[i].CopyDeviceToCpu();
      tokens[i] = static_cast<int32_t>(
          std::max_element(values.begin(), values.end()) - values.begin());
    }
  }
  return tokens;
}

bool TryGreedyTokensToDevice(
    const std::shared_ptr<DecoderOnly_Model>& model,
    std::vector<DeviceSpan<float>>& logits,
    DeviceSpan<int32_t> tokens) {
  if (tokens.size() != logits.size()) {
    return false;
  }

  const size_t vocab_size = static_cast<size_t>(model->config_->model.vocab_size);
  const bool contiguous = !logits.empty() && std::all_of(
                                                 logits.begin(), logits.end(),
                                                 [&](DeviceSpan<float>& row) {
                                                   const size_t index = &row - logits.data();
                                                   return row.size() == vocab_size &&
                                                          row.SameBufferAs(logits.front()) &&
                                                          row.Span().data() ==
                                                              logits.front().Span().data() +
                                                                  index * vocab_size;
                                                 });
  if (contiguous) {
    return model->p_device_->ArgMaxDevice(
        logits.front().Span().data(), Ort::TypeToTensorType<float>,
        static_cast<int>(logits.size()), model->config_->model.vocab_size, tokens);
  }

  for (size_t i = 0; i < logits.size(); ++i) {
    if (!model->p_device_->ArgMaxDevice(
            logits[i].Span().data(), Ort::TypeToTensorType<float>, 1,
            model->config_->model.vocab_size, tokens.subspan(i, 1))) {
      return false;
    }
  }
  return true;
}

}  // namespace

Engine::Engine(std::shared_ptr<Model> model)
    : Engine(model, CreateDependencies(model)) {}

Engine::Engine(std::shared_ptr<Model> model, EngineDependencies dependencies)
    : model_{std::move(model)},
      cache_manager_{std::move(dependencies.cache_manager)},
      snapshot_cache_{std::move(dependencies.snapshot_cache)},
      scheduler_{std::move(dependencies.scheduler)},
      model_executor_{std::move(dependencies.model_executor)},
      mtp_model_{std::move(dependencies.mtp_model)},
      mtp_cache_manager_{std::move(dependencies.mtp_cache_manager)},
      mtp_model_executor_{std::move(dependencies.mtp_model_executor)},
      dflash2_drafter_{std::move(dependencies.dflash2_drafter)},
      dflash2_prefix_checkpoints_enabled_{dependencies.dflash2_prefix_checkpoints_enabled},
      make_step_error_{dependencies.make_step_error
                           ? dependencies.make_step_error
                           : MakeEngineStepError} {
  // Fail fast on a missing collaborator rather than crashing later on first use.
  if (!model_) {
    throw std::runtime_error("Engine requires a non-null model.");
  }
  if (auto packed = std::dynamic_pointer_cast<DecoderOnly_Model>(model_); packed && packed->vision_) {
    stop_tokenizer_ = packed->vision_->processor->tokenizer_;
    const auto& batching = *model_->config_->engine.dynamic_batching;
    media_store_ = std::make_unique<MediaStore>(std::move(packed), batching.media_host_bytes, batching.media_device_bytes);
  }
  if (!cache_manager_) {
    throw std::runtime_error("Engine requires a non-null cache manager.");
  }
  if (!scheduler_) {
    throw std::runtime_error("Engine requires a non-null scheduler.");
  }
  if (!model_executor_) {
    throw std::runtime_error("Engine requires a non-null model executor.");
  }
  if (dflash2_prefix_checkpoints_enabled_ && (!dflash2_drafter_ || !snapshot_cache_)) {
    throw std::runtime_error("DFlash prefix snapshots require a drafter and an Engine snapshot cache.");
  }
  if (dflash2_drafter_ && snapshot_cache_) {
    dflash2_drafter_->InitializeSnapshotCache(snapshot_cache_);
  }
  backend_capabilities_ = ResolveBackendCapabilities(
      *model_, *cache_manager_, *scheduler_, *model_executor_, dependencies.backend_capabilities);
  if (dflash2_drafter_ && model_->config_->model.dflash2.tree_budget > 0 &&
      MaxDraftTreeTokensPerStep() == 0) {
    if (mtp_model_) {
      throw std::runtime_error("UBTree tree verification cannot be used with an MTP head.");
    }
    throw std::runtime_error(
        "UBTree tree verification (model.ubtree.tree_budget > 0) requires a target with a rank-1 int32 "
        "tree_parent_ids input and fixed state that supports tree replay (causal conv and gated delta "
        "net only); set tree_budget to 0 for this target.");
  }
  fatal_contract_fallback_error_ =
      MakeFatalFallbackError(StepOutcomeKind::ExecutionContractFailure);
  fatal_execution_fallback_error_ =
      MakeFatalFallbackError(StepOutcomeKind::FatalExecutionFailure);
  const size_t max_batch_size = cache_manager_->MaxBatchSize();
  if (fatal_events_.max_size() < kFatalEventOverhead ||
      max_batch_size > (fatal_events_.max_size() - kFatalEventOverhead) /
                           kMaxGeneratedTokensPerStep) {
    throw std::overflow_error(
        "Engine event capacity exceeds the supported size.");
  }
  max_step_event_count_ =
      max_batch_size * kMaxGeneratedTokensPerStep;
  step_plan_.requests.reserve(max_batch_size);
  step_results_.reserve(max_batch_size);
  staged_event_order_.reserve(max_batch_size);
  pending_events_.reserve(max_step_event_count_);
  staged_events_.reserve(max_step_event_count_);
  fatal_events_.reserve(max_step_event_count_ + 1);
  mtp_requests_.reserve(max_batch_size);
  if (dflash2_drafter_) {
    // Sized here so a committed step never has to grow them, which would make an optional drafter
    // able to fail the step with a bad_alloc.
    dflash2_feeds_.reserve(max_batch_size);
    dflash2_draft_widths_.reserve(max_batch_size);
    dflash2_step_confidence_.reserve(kMaxDraftTokensPerStep);
    std::tie(dflash2_max_drafting_requests_, dflash2_max_verify_rows_) =
        Dflash2ConcurrencyLimits(model_->config_->model.dflash2.max_drafting_requests,
                                 model_->config_->model.dflash2.max_verify_rows);
    GetEnv("ORTGENAI_UBTREE_ADAPTIVE", dflash2_adaptive_tree_enabled_);
    if (const auto margin = GetEnv("ORTGENAI_UBTREE_ADAPTIVE_MARGIN"); !margin.empty()) {
      const float parsed = std::strtof(margin.c_str(), nullptr);
      if (parsed > 0.0f && std::isfinite(parsed)) dflash2_adaptive_tree_margin_ = parsed;
    }
    dflash2_drafts_.reserve(max_batch_size);
    dflash2_draft_distributions_.reserve(max_batch_size);
    dflash2_lattices_.reserve(max_batch_size);
    dflash2_rng_checkpoints_.reserve(max_batch_size);
    if (model_->config_->model.dflash2.tree_budget > 0 && model_->p_device_->GetType() == DeviceType::CUDA) {
      host_exchange_ = model_->p_device_->CreateHostExchange(kExchangeBytes);
    }
  }
  WarnOnClampedDraftWidth();
  if (auto decoder_model = std::dynamic_pointer_cast<DecoderOnly_Model>(model_);
      decoder_model && decoder_model->cpu_embedding_) {
    decoder_model->cpu_embedding_->InitializeGpuPlacement(*decoder_model, GetOrtEnv());
  }
}

void Engine::WarnOnClampedDraftWidth() const {
  // Without a hosted drafter nothing reads speculative.max_draft_tokens, so there is nothing to
  // clamp. Log() asserts that logging is enabled, so the guard has to come before the call.
  if ((!dflash2_drafter_ && !mtp_model_) || !g_log.enabled || !g_log.warning) {
    return;
  }
  const auto requested = static_cast<size_t>(model_->config_->speculative.max_draft_tokens);
  // MaxDraftTokensPerStep() already folds the state-update capacity, the paged query limit and
  // kMaxDraftTokensPerStep into one number, so a single warning can name the real width.
  size_t effective = MaxDraftTokensPerStep();
  if (dflash2_drafter_) {
    effective = std::min(effective, dflash2_drafter_->NumDraftTokens());
  }
  if (mtp_model_ && mtp_model_->index_share_config_.base_capacity > 0) {
    effective = std::min(effective, static_cast<size_t>(mtp_model_->index_share_config_.max_draft_tokens));
  }
  if (requested <= effective) {
    return;
  }
  try {
    Log("warning",
        "speculative.max_draft_tokens is " + std::to_string(requested) + " but this engine " +
            (effective == 0
                 ? "cannot verify draft tokens, so speculative decoding is disabled."
                 : "can verify at most " + std::to_string(effective) +
                       " per step, so each step will draft only " + std::to_string(effective) +
                       " tokens."));
  } catch (...) {
    // Diagnostics must not turn a constructible Engine into a construction failure.
  }
}

Engine::~Engine() {
  while (!tracked_requests_.empty()) {
    auto request = std::move(tracked_requests_.back());
    tracked_requests_.pop_back();
    DetachRequestForTeardown(request);
  }
}

void ValidateMtpModelCompatibility(const Config& config,
                                   const ModelStateMetadata& target_metadata,
                                   const ModelStateMetadata& head_metadata) {
  const auto& mtp = config.model.mtp;
  if (mtp.main_hidden_states.empty() ||
      !target_metadata.HasOutput(mtp.main_hidden_states)) {
    throw std::runtime_error(
        "model.mtp.main_hidden_states must name a main-model output.");
  }
  if (mtp.inputs.hidden_states.empty() ||
      !head_metadata.HasInput(mtp.inputs.hidden_states)) {
    throw std::runtime_error(
        "model.mtp.inputs.hidden_states must name an MTP-head input.");
  }

  const auto target_shape =
      target_metadata.GetOutputShape(mtp.main_hidden_states);
  const auto head_shape = head_metadata.GetInputShape(mtp.inputs.hidden_states);
  if (target_shape.size() != 2 || head_shape.size() != 2 ||
      target_shape[1] <= 0 || head_shape[1] <= 0 ||
      target_shape[1] != head_shape[1]) {
    throw std::runtime_error(
        "MTP requires matching 2-D hidden-state tensors with a positive static width.");
  }
  if (target_metadata.GetOutputDataType(mtp.main_hidden_states) !=
      head_metadata.GetInputDataType(mtp.inputs.hidden_states)) {
    throw std::runtime_error(
        "MTP requires matching main-output and head-input hidden-state tensor types.");
  }
}

EngineDependencies Engine::CreateDependencies(std::shared_ptr<Model> model) {
  return CreateEngineBackend(std::move(model)).dependencies;
}

void Engine::PrepareDflash2Feeds(const StepPlan& plan,
                                 const std::vector<RequestStepResult>& results) {
  const auto& dflash2_cfg = model_->config_->model.dflash2;
  const bool tree_mode = dflash2_cfg.tree_budget > 0;
  // Requests that decode this step (a prefill chunk that has not produced its first token does not draft).
  size_t decoding_requests = 0;
  for (size_t i = 0; i < plan.requests.size(); ++i) {
    if (results[i].token_appended && !results[i].done) ++decoding_requests;
  }
  const size_t concurrency_cap =
      Dflash2ConcurrencyDraftCap(decoding_requests, dflash2_max_drafting_requests_, dflash2_max_verify_rows_);
  dflash2_feeds_.clear();
  dflash2_feeds_.reserve(plan.requests.size());
  dflash2_draft_widths_.clear();
  dflash2_draft_widths_.reserve(plan.requests.size());
  for (size_t i = 0; i < plan.requests.size(); ++i) {
    const auto& entry = plan.requests[i];
    const bool greedy = entry.request->TurnPolicy().IsGreedy();
    using Proposal = Config::Model::Dflash2::SampledProposal;
    const Proposal sampled_proposal =
        greedy ? Proposal::None : model_->config_->model.dflash2.sampled_proposal;
    const bool independent_sampling = !tree_mode && sampled_proposal == Proposal::Independent;
    // A sampled turn without a positive top_k fails draft validation unless UBTree tree verify is active.
    const bool drafts_enabled =
        greedy || (sampled_proposal != Proposal::None &&
                   (tree_mode || entry.request->TurnPolicy().top_k > 0));
    const size_t accepted = entry.request->AcceptedDraftTokenCount();
    if (accepted > entry.draft_token_count) {
      throw std::logic_error("DFlash 2 observed more accepted drafts than the target planned.");
    }
    // Rejected draft rows carry hidden states for tokens that were never committed; drop them.
    const size_t valid_rows =
        entry.unprocessed_token_count - (entry.draft_token_count - accepted);
    // The step's rows start at the processed cursor, which is also what the decoder passes as
    // past_sequence_lengths. Deriving it from sequence_length_before instead would be wrong for a
    // prefill chunk, whose unprocessed count is the chunk rather than the whole pending suffix.
    const size_t first_position = static_cast<size_t>(entry.request->ProcessedSequenceLength());

    Dflash2Drafter::Feed feed;
    feed.request = entry.request.get();
    if (entry.prefix_match) {
      feed.prefix_checkpoint = entry.prefix_match->draft_checkpoint;
    }
    feed.aux_row_begin = entry.packed_token_offset;
    feed.aux_row_count = valid_rows;
    feed.first_position = first_position;
    feed.draft_eligible = drafts_enabled;
    feed.wants_independent_sampling = independent_sampling;
    feed.wants_lattice = tree_mode || sampled_proposal == Proposal::Lattice;

    // The committed length this step ends at: the accepted prefix plus the token just sampled.
    const int64_t length_after_step = static_cast<int64_t>(first_position + valid_rows) +
                                      (results[i].token_appended ? 1 : 0);
    // For a windowed ring drafter without prefix checkpoints, prefill rows earlier than
    // (prompt_end - context_window) will be completely overwritten in the ring before the first
    // draft proposal; skip or trim them so multi-chunk prompts only ingest the final window.
    // Only a draft-eligible request of a drafter that can rejoin mid-sequence is released here:
    // any other request could not be admitted again at the trimmed position.
    const size_t win = dflash2_drafter_->RejoinContextWindow();
    if (feed.draft_eligible && win > 0 && !results[i].token_appended &&
        !dflash2_prefix_checkpoints_enabled_ && !feed.prefix_checkpoint &&
        !dflash2_drafter_->UsesTargetBlockTables()) {
      const size_t prompt_end = static_cast<size_t>(
          std::max<int64_t>(0, entry.request->CurrentSequenceLength()));
      if (prompt_end >= first_position + valid_rows && prompt_end - first_position > win) {
        const size_t window_start = prompt_end - win;
        if (first_position + valid_rows <= window_start) {
          dflash2_drafter_->Release(feed.request);
          feed.draft_eligible = false;
        } else if (window_start > first_position) {
          dflash2_drafter_->Release(feed.request);
          const size_t drop = window_start - first_position;
          feed.first_position += drop;
          feed.aux_row_begin += drop;
          feed.aux_row_count -= drop;
        }
      }
    }
    const size_t sequence_limit = entry.request->MaxSessionTokens();
    const size_t remaining_turn_tokens = entry.request->RemainingTurnTokenBudget();
    const size_t remaining_turn_tokens_after_step =
        results[i].visible_token_count < remaining_turn_tokens
            ? remaining_turn_tokens - results[i].visible_token_count
            : 0;
    const size_t effective_turn_budget =
        tree_mode && remaining_turn_tokens_after_step > 1
            ? std::numeric_limits<size_t>::max()
            : remaining_turn_tokens_after_step;
    const size_t req_cfg_cap =
        tree_mode ? EffectiveUbTreeDraftCap(*model_->config_, plan.requests.size(), length_after_step)
                  : dflash2_drafter_->NumDraftTokens();
    const size_t req_max_drafts = std::min(MaxDraftTokensPerStep(), req_cfg_cap);
    const size_t budget_width = Dflash2DraftWidth(
        req_max_drafts, static_cast<size_t>(entry.request->SpeculativeOptions().max_draft_tokens),
        static_cast<size_t>(length_after_step), sequence_limit,
        effective_turn_budget);
    size_t width = std::min(concurrency_cap, budget_width);
    // A budget-truncated tail would verify a width that no CUDA graph holds, which SimpleDecoder runs eagerly. Where
    // the full width adapts, the widest adaptive bucket within the budget reuses an already captured graph instead.
    // A binding concurrency cap is the steady width itself, so it is left alone.
    const size_t full_width =
        std::min(req_max_drafts, static_cast<size_t>(std::max(0, entry.request->SpeculativeOptions().max_draft_tokens)));
    if (!tree_mode && concurrency_cap >= full_width && width < full_width &&
        BlockDrafter::IsAdaptiveDraftEnabled(model_->config_->model.dflash2, plan.requests.size(), greedy,
                                             full_width)) {
      const auto buckets = BlockDrafter::AdaptiveDraftBuckets(dflash2_drafter_->NumDraftTokens());
      // The span has no reverse iterators under the C++17 fallback, so scan backward by index.
      for (size_t k = buckets.size(); k > 0; --k) {
        if (buckets[k - 1] <= width) {
          width = buckets[k - 1];
          break;
        }
      }
    }
    feed.wants_drafts = drafts_enabled && width > 0 &&
                        results[i].token_appended && !results[i].done &&
                        !entry.request->DraftTokenValidationError(tree_mode);
    // A single request's tree adapts its node budget (PublishDflash2DraftResults) where a path would adapt its width.
    feed.adaptive_draft_width =
        feed.wants_drafts &&
        (tree_mode ? dflash2_adaptive_tree_enabled_ && dflash2_cfg.adaptive_tree_budget > 0 &&
                         plan.requests.size() == 1 && width == static_cast<size_t>(dflash2_cfg.tree_budget)
                   : BlockDrafter::IsAdaptiveDraftEnabled(model_->config_->model.dflash2, plan.requests.size(),
                                                          greedy, width));
    feed.anchor_token = results[i].token;
    dflash2_feeds_.push_back(feed);
    dflash2_draft_widths_.push_back(width);
  }
}

void Engine::RunDflash2Proposal(ScheduledRequests& scheduled_requests) {
  if (dflash2_feeds_.empty()) {
    return;
  }
  Tensor* aux_hidden_states = scheduled_requests.AuxHiddenStates();
  if (!aux_hidden_states) {
    throw std::logic_error("The main decoder did not expose auxiliary hidden states for DFlash 2.");
  }

  if (dflash2_drafter_->UsesTargetBlockTables()) {
    for (auto& feed : dflash2_feeds_) {
      feed.target_blocks = cache_manager_->RequestBlocks(feed.request);
    }
  }
  Dflash2Drafter::DeferredLattice deferred{};
  const bool defer = CanDeferDraftTree();
  if (defer) {
    if (++exchange_ticket_ == 0) ++exchange_ticket_;
    deferred = {host_exchange_.get(), 0, exchange_ticket_};
  }
  if (dflash2_drafter_->Propose(*aux_hidden_states, dflash2_feeds_, dflash2_drafts_,
                                &dflash2_draft_distributions_, &dflash2_lattices_, /*device_selection=*/false,
                                defer ? &deferred : nullptr)) {
    ++speculative_stats_.draft_forward_passes;
  }
  ReleaseConsumedDflash2Checkpoints();
  if (deferred.published) {
    DeferDraftTree();
    return;
  }
  PublishDflash2DraftResults();
}

namespace {

// Grows a draft tree to `size` nodes with a path below its last node, which has no children. Any draft is valid: the target
// rejects what it does not choose. With distributions, the new drafts are certain.
void PadDraftTree(size_t size, std::vector<int32_t>& tokens, std::vector<int32_t>& parent_ids,
                  std::vector<int32_t>& depths, std::vector<TargetTokenSelection>* distributions) {
  if (parent_ids.empty()) {
    parent_ids.assign(1, -1);
    depths.assign(1, 0);
  }
  while (tokens.size() < size) {
    parent_ids.push_back(static_cast<int32_t>(tokens.size()));
    depths.push_back(depths.back() + 1);
    tokens.push_back(0);
    if (distributions) {
      TargetTokenSelection certain;
      certain.indices.assign(1, 0);
      certain.probs.assign(1, 1.0f);
      distributions->push_back(std::move(certain));
    }
  }
}

}  // namespace

bool Engine::CanDeferDraftTree() const {
  static const bool enabled = [] {
    bool value = true;
    GetEnv("ORTGENAI_DEFER_DRAFT_TREE", value);
    return value;
  }();
  const auto& config = model_->config_->model.dflash2;
  if (!enabled || !host_exchange_ || config.tree_budget <= 0 || dflash2_feeds_.size() != 1 ||
      tracked_requests_.size() != 1) {
    return false;
  }
  const auto& feed = dflash2_feeds_[0];
  const size_t width = dflash2_draft_widths_[0];
  return feed.wants_drafts && feed.wants_lattice && !feed.adaptive_draft_width && width > 0 && width < 1024 &&
         !feed.request->HasGuidance() && !feed.request->HasDelimitedGuidance() &&
         dflash2_drafter_->LatticeBytes() > 0 && dflash2_drafter_->LatticeBytes() <= kExchangeLatticeBytes;
}

void Engine::DeferDraftTree() {
  auto& request = *dflash2_feeds_[0].request;
  deferred_tree_size_ = dflash2_draft_widths_[0];
  std::vector<int32_t> tokens, parent_ids, depths;
  PadDraftTree(deferred_tree_size_, tokens, parent_ids, depths, nullptr);
  request.SetDraftTree(tokens, parent_ids, depths);
  deferred_tree_request_ = tracked_requests_.front();
}

CopyDrafter::Proposal Engine::ProposeCopy(Request& request, size_t budget) const {
  if (!request.copy_drafter_) {
    request.copy_drafter_ =
        std::make_unique<CopyDrafter>(static_cast<size_t>(model_->config_->model.dflash2.copy_min_match));
  }
  return request.copy_drafter_->Propose(request.CommittedTokensCpu(), budget);
}

void Engine::ResolveDraftTree(bool staged) noexcept {
  const auto request = std::move(deferred_tree_request_);
  deferred_tree_request_ = nullptr;
  if (!request || !request->HasDraftTree() || request->PendingDraftTokenCount() != deferred_tree_size_) return;
  deferred_copy_.reset();
  try {
    // An error leaves the placeholder, which the target rejects.
    if (model_->config_->model.dflash2.copy_min_match > 0) deferred_copy_ = ProposeCopy(*request, deferred_tree_size_);
    host_exchange_->AwaitPublish(exchange_ticket_);
    dflash2_lattices_.resize(1);
    dflash2_drafter_->ReadLattice(host_exchange_->Host().first(dflash2_drafter_->LatticeBytes()), dflash2_lattices_[0]);
    PublishDflash2DraftResults(staged ? DraftTarget::kStagedPlaceholder : DraftTarget::kPlaceholder);
  } catch (...) {
    try {
      RecordDflash2Failure(std::current_exception(), false);
    } catch (...) {
    }
  }
}

void Engine::PublishDflash2PrefixCheckpoints() {
  if (!dflash2_prefix_checkpoints_enabled_ || dflash2_feeds_.empty()) {
    return;
  }
  for (size_t i = 0; i < dflash2_feeds_.size(); ++i) {
    const auto& entry = step_plan_.requests[i];
    const auto& feed = dflash2_feeds_[i];
    // Target-mapped context stays mirrored even when this turn cannot use proposals.
    if (!entry.is_prefill ||
        (!feed.draft_eligible && !dflash2_drafter_->UsesTargetBlockTables()) ||
        feed.first_position + feed.aux_row_count != entry.target_cache_slots) {
      continue;
    }
    auto boundary = cache_manager_->DraftBoundary(entry.request_id, entry.target_cache_slots);
    if (!boundary ||
        !dflash2_drafter_->CanCapturePrefix(feed.request, entry.target_cache_slots)) {
      continue;
    }
    try {
      // An exact-prompt endpoint cannot serve identical replay. Publish it only with spare
      // storage, so it cannot evict an earlier checkpoint that can.
      const bool preserve_existing =
          dflash2_drafter_->UsesTargetBlockTables() &&
          entry.target_cache_slots == static_cast<size_t>(entry.sequence_length_before);
      auto target_window = cache_manager_->CaptureWindowPrefix(
          feed.request, entry.target_cache_slots, preserve_existing);
      if (cache_manager_->WindowPrefixSnapshotEnabled() && !target_window) {
        cache_manager_->RecordPrefixPublicationRefusal();
        continue;
      }
      auto checkpoint = dflash2_drafter_->CapturePrefix(
          feed.request, entry.target_cache_slots, std::move(target_window));
      if (!checkpoint || !cache_manager_->AttachDraftCheckpoint(*boundary, std::move(checkpoint))) {
        cache_manager_->RecordPrefixPublicationRefusal();
      }
    } catch (const std::bad_alloc&) {
      cache_manager_->RecordPrefixPublicationRefusal();
    }
  }
}

void Engine::ReleaseConsumedDflash2Checkpoints() noexcept {
  for (auto& feed : dflash2_feeds_) {
    feed.prefix_checkpoint.reset();
  }
}

void Engine::PublishDflash2DraftResults(DraftTarget target) {
  dflash2_rng_checkpoints_.clear();
  try {
    for (size_t i = 0; i < dflash2_feeds_.size(); ++i) {
      auto& drafts = dflash2_drafts_[i];
      auto& distributions = dflash2_draft_distributions_[i];
      const Dflash2Lattice* lattice =
          i < dflash2_lattices_.size() && dflash2_lattices_[i].top_k != 0 ? &dflash2_lattices_[i]
                                                                          : nullptr;
      if (drafts.empty() && distributions.empty() && !lattice) {
        continue;
      }
      Request& request = *dflash2_feeds_[i].request;
      const auto& dflash2_cfg = model_->config_->model.dflash2;
      const auto set_tree = [&](std::vector<int32_t>& tokens, std::vector<int32_t>& parents, std::vector<int32_t>& depths,
                                std::vector<TargetTokenSelection>* tree_distributions) {
        if (target != DraftTarget::kRequest) {
          PadDraftTree(deferred_tree_size_, tokens, parents, depths, tree_distributions);
        }
        const auto given = tree_distributions ? std::span<const TargetTokenSelection>{*tree_distributions}
                                              : std::span<const TargetTokenSelection>{};
        if (target == DraftTarget::kStagedPlaceholder) {
          request.ReplaceStagedDraftTree(tokens, parents, depths, given);
        } else {
          request.SetDraftTree(tokens, parents, depths, given);
        }
      };
      if (dflash2_cfg.tree_budget > 0 && lattice) {
        std::vector<int32_t> tree_parents;
        std::vector<int32_t> tree_depths;
        const auto& policy = request.TurnPolicy();
        static const bool sampled_ubtree_enabled = []() {
          bool enabled = true;
          GetEnv("ORTGENAI_UBTREE_SAMPLED_DRAFT", enabled);
          return enabled;
        }();
        // greedy_path verifies a deterministic tree by sampling the target and matching, so only the
        // lattice proposal samples the tree from the drafter distribution.
        const bool sample_tree = !policy.IsGreedy() && sampled_ubtree_enabled &&
                                 dflash2_cfg.sampled_proposal ==
                                     Config::Model::Dflash2::SampledProposal::Lattice;
        const size_t supertree_width = static_cast<size_t>(dflash2_cfg.supertree_width);
        size_t budget = dflash2_draft_widths_[i];
        if (dflash2_cfg.copy_min_match > 0) {
          const auto copy = deferred_copy_ ? *deferred_copy_ : ProposeCopy(request, budget);
          deferred_copy_.reset();
          // A sampled tree carries the distributions its tokens were drawn from, which copies do not have. Without
          // them, the target samples and the tree is matched, so a sampled turn takes a copy only in place of the tree.
          if (!copy.tokens.empty() && (copy.proven || !sample_tree)) {
            drafts.clear();
            const size_t tree_nodes = copy.proven ? budget - copy.tokens.size() : (budget + 1) / 2;
            tree_parents.clear();
            if (tree_nodes > 0) {
              BuildUbTreeProposal(*lattice, dflash2_feeds_[i].anchor_token, tree_nodes, supertree_width,
                                  dflash2_cfg.tree_depth_bonus, drafts, tree_parents, tree_depths,
                                  dflash2_cfg.tree_temperature);
            }
            AddDraftPath(copy.tokens, budget, drafts, tree_parents, tree_depths);
            set_tree(drafts, tree_parents, tree_depths, nullptr);
            continue;
          }
        }
        bool built = false;  // drafts / tree_parents / tree_depths hold the deterministic tree of `budget` nodes
        if (dflash2_feeds_[i].adaptive_draft_width) {
          // The deterministic tree decides, before a sampled tree draws anything: the full tree is verified only when
          // its expected tokens per round exceed those of its best adaptive_tree_budget nodes by more than their
          // round-cost ratio times a margin for the drafter's overconfidence.
          const size_t narrow = static_cast<size_t>(dflash2_cfg.adaptive_tree_budget);
          BuildUbTreeProposal(*lattice, dflash2_feeds_[i].anchor_token, budget, supertree_width,
                              dflash2_cfg.tree_depth_bonus, drafts, tree_parents, tree_depths,
                              dflash2_cfg.tree_temperature, &dflash2_tree_log_probs_, &dflash2_tree_scores_);
          built = true;
          if (drafts.size() > narrow) {
            const float wide_tokens = UbTreeExpectedTokens(dflash2_tree_log_probs_);
            auto& trimmed = dflash2_tree_trimmed_;
            trimmed.tokens.assign(drafts.begin(), drafts.end());
            trimmed.parent_ids.assign(tree_parents.begin(), tree_parents.end());
            trimmed.depths.assign(tree_depths.begin(), tree_depths.end());
            TrimUbTreeProposal(narrow, trimmed.tokens, trimmed.parent_ids, trimmed.depths, dflash2_tree_log_probs_,
                               dflash2_tree_scores_);
            const float narrow_tokens = UbTreeExpectedTokens(dflash2_tree_log_probs_);
            if (!(wide_tokens >
                  dflash2_adaptive_tree_margin_ * dflash2_cfg.adaptive_tree_cost_ratio * narrow_tokens)) {
              budget = narrow;
              drafts.swap(trimmed.tokens);
              tree_parents.swap(trimmed.parent_ids);
              tree_depths.swap(trimmed.depths);
            }
          }
        }
        if (sample_tree) {
          dflash2_rng_checkpoints_.emplace_back(&request, request.draft_rng_);
          SampleUbTreeProposal(*lattice, dflash2_feeds_[i].anchor_token, budget, supertree_width,
                               dflash2_cfg.tree_depth_bonus,
                               policy.temperature, policy.top_k, policy.top_p,
                               request.draft_rng_, drafts, tree_parents, tree_depths,
                               distributions, dflash2_cfg.tree_temperature, dflash2_cfg.tree_tail_temperature);
          if (!drafts.empty() || target != DraftTarget::kRequest) {
            set_tree(drafts, tree_parents, tree_depths, &distributions);
          } else {
            request.SetDraftTokens({});
          }
          continue;
        }
        if (!built) {
          BuildUbTreeProposal(*lattice, dflash2_feeds_[i].anchor_token, budget, supertree_width,
                              dflash2_cfg.tree_depth_bonus, drafts, tree_parents, tree_depths,
                              dflash2_cfg.tree_temperature);
        }
        set_tree(drafts, tree_parents, tree_depths, nullptr);
        continue;
      }
      if (lattice) {
        dflash2_rng_checkpoints_.emplace_back(&request, request.draft_rng_);
        const auto& policy = request.TurnPolicy();
        size_t width = dflash2_draft_widths_[i];
        if (dflash2_feeds_[i].adaptive_draft_width) {
          // Chosen from the lattice's greedy walk before any candidate is sampled. A width that read the sampled path
          // would keep a draft depending on its own value, which biases the verified distribution.
          Dflash2LatticeGreedyConfidence(*lattice, width, dflash2_step_confidence_);
          width = std::min(width, dflash2_drafter_->SelectAdaptiveDraftWidth(&request, dflash2_step_confidence_,
                                                                             /*sampled=*/true));
        }
        Dflash2SampleLatticePath(*lattice, width, policy.temperature, policy.top_k, policy.top_p,
                                 request.draft_rng_, drafts, distributions);
        request.SetSampledDraftTokens(drafts, distributions);
        continue;
      }
      // The drafter always emits its full block; a request with a narrower budget takes the prefix
      // of the same greedy path.
      if (!distributions.empty()) {
        dflash2_rng_checkpoints_.emplace_back(dflash2_feeds_[i].request,
                                              dflash2_feeds_[i].request->draft_rng_);
        distributions.resize(std::min(distributions.size(), dflash2_draft_widths_[i]));
        dflash2_feeds_[i].request->SetDraftTokenDistributions(
            distributions);
      } else {
        drafts.resize(std::min(drafts.size(), dflash2_draft_widths_[i]));
        dflash2_feeds_[i].request->SetDraftTokens(drafts);
      }
    }
  } catch (...) {
    for (const auto& [request, rng] : dflash2_rng_checkpoints_)
      request->draft_rng_ = rng;
    dflash2_rng_checkpoints_.clear();
    throw;
  }
  dflash2_rng_checkpoints_.clear();
}

void Engine::RecordDflash2Failure(std::exception_ptr error, bool contract_error) {
  for (const auto& feed : dflash2_feeds_) {
    if (feed.request) {
      feed.request->SetDraftTokens({});
    }
  }
  dflash2_feeds_.clear();
  // The drafter's cached context stops being contiguous with the target the moment a step's rows
  // are not ingested, and its contiguity check is a contract violation. Forget every in-flight
  // request instead, so the retry budget below is spent on real drafter failures rather than on
  // the bookkeeping gap the first failure left behind.
  try {
    dflash2_drafter_->ReleaseAll();
  } catch (...) {
    // The drafter cache could not be returned to a known state. Never reuse it, and let the caller
    // route the cleanup failure through the Engine's error handling.
    ++speculative_stats_.standard_fallback_steps;
    ++speculative_stats_.dflash2_failures;
    if (!dflash2_disabled_) {
      dflash2_disabled_ = true;
      ++speculative_stats_.dflash2_disables;
      dflash2_drafter_->NoteDisabled();
    }
    throw;
  }
  ++speculative_stats_.standard_fallback_steps;
  ++speculative_stats_.dflash2_failures;
  ++dflash2_consecutive_failures_;
  const bool disable_dflash2 = contract_error ||
                               dflash2_consecutive_failures_ >= kDflash2FailureDisableThreshold;
  dflash2_disabled_ = disable_dflash2;
  if (disable_dflash2) {
    ++speculative_stats_.dflash2_disables;
    if (dflash2_drafter_) {
      dflash2_drafter_->NoteDisabled();
    }
  }
  if (dflash2_consecutive_failures_ != 1 && !disable_dflash2) {
    return;
  }
  // Log() asserts that logging is enabled, and an assertion abort is not catchable, so the guard
  // has to come before the call rather than inside the try below.
  if (!g_log.enabled || !g_log.warning) {
    return;
  }
  try {
    Log("warning", AddExceptionCause(
                       contract_error
                           ? "Disabling DFlash 2 after a proposal contract failure."
                       : disable_dflash2
                           ? "Disabling DFlash 2 after repeated proposal failures."
                           : "DFlash 2 proposal failed; using target-only decoding for this step.",
                       error));
  } catch (...) {
    // Diagnostics must not turn an optional drafter failure into a target failure.
  }
}

std::unique_ptr<Engine::MtpStep> Engine::PrepareMtpStep(
    const StepPlan& target_plan,
    const std::vector<RequestStepResult>& target_results,
    ScheduledRequests& target_requests) {
  if (!mtp_model_ || mtp_disabled_ || MaxDraftTokensPerStep() == 0) {
    return nullptr;
  }
  if (target_results.size() != target_plan.requests.size()) {
    throw std::logic_error("MTP preparation requires one target result per planned request.");
  }

  Tensor* target_hidden_states = target_requests.HiddenStates();
  if (!target_hidden_states) {
    throw std::logic_error("The main decoder did not expose hidden states for its MTP head.");
  }
  const auto target_hidden_shape = target_hidden_states->GetShape();
  if (target_hidden_shape.size() != 2 ||
      target_hidden_shape[0] != static_cast<int64_t>(target_plan.token_count) ||
      target_hidden_shape[1] <= 0) {
    throw std::logic_error("The main decoder hidden-state shape does not match its packed step plan.");
  }
  const int64_t hidden_size = target_hidden_shape[1];
  const auto hidden_type = target_hidden_states->GetType();
  const auto& mtp_hidden_name = mtp_model_->config_->model.decoder.inputs.hidden_states;
  if (hidden_type != mtp_model_->session_info_.GetInputDataType(mtp_hidden_name)) {
    throw std::logic_error("The main and MTP hidden-state element types do not match.");
  }

  struct Feed {
    std::shared_ptr<Request> target;
    std::shared_ptr<Request> shadow;
    std::vector<int32_t> tokens;
    size_t target_hidden_row{};
    size_t max_draft_tokens{};
    bool newly_created{};
  };
  std::vector<Feed> feeds;
  feeds.reserve(target_plan.requests.size());
  std::vector<std::shared_ptr<Request>> checkpointed_shadows;
  checkpointed_shadows.reserve(target_plan.requests.size());
  const auto restore_checkpointed_shadows = [&]() {
    std::exception_ptr rollback_error;
    for (auto it = checkpointed_shadows.rbegin();
         it != checkpointed_shadows.rend(); ++it) {
      try {
        (*it)->RestoreStateForTransaction();
      } catch (...) {
        if (!rollback_error) {
          rollback_error = std::current_exception();
        }
      }
    }
    if (rollback_error) {
      std::rethrow_exception(rollback_error);
    }
  };
  const auto rollback_setup_and_rethrow =
      [&](std::exception_ptr setup_error) -> void {
    try {
      restore_checkpointed_shadows();
    } catch (...) {
      auto message = AddExceptionCause(
          "MTP shadow setup failed.", setup_error);
      message = AddExceptionCause(
          std::move(message) + " Shadow rollback also failed.",
          std::current_exception());
      throw MtpRollbackError(std::move(message));
    }
    std::rethrow_exception(setup_error);
  };
  size_t total_rows = 0;
  try {
    for (size_t i = 0; i < target_plan.requests.size(); ++i) {
      const auto& entry = target_plan.requests[i];
      const auto& result = target_results[i];
      const int64_t committed_length_after_step =
          entry.request->CurrentSequenceLength();
      const size_t sequence_limit = entry.request->MaxSessionTokens();
      const size_t remaining_turn_tokens =
          entry.request->RemainingTurnTokenBudget();
      const size_t remaining_turn_tokens_after_step =
          result.visible_token_count < remaining_turn_tokens
              ? remaining_turn_tokens - result.visible_token_count
              : 0;
      const size_t exported_draft_capacity = mtp_model_->index_share_config_.base_capacity > 0
                                                 ? static_cast<size_t>(mtp_model_->index_share_config_.max_draft_tokens)
                                                 : MaxDraftTokensPerStep();
      const size_t max_draft_tokens = std::min({MaxDraftTokensPerStep(), exported_draft_capacity,
                                                static_cast<size_t>(entry.request->SpeculativeOptions().max_draft_tokens),
                                                static_cast<size_t>(committed_length_after_step) + 1 < sequence_limit
                                                    ? sequence_limit - static_cast<size_t>(committed_length_after_step) - 1
                                                    : size_t{0},
                                                remaining_turn_tokens_after_step > 1
                                                    ? remaining_turn_tokens_after_step - 1
                                                    : size_t{0}});
      // A stop-enabled request is intentionally not excluded here: generic target verification
      // (Request::CommitAcceptedDraftsForTransaction for greedy, the per-stage loop in
      // ScheduledRequests::GenerateNextTokensForTransaction for sampled/batched) truncates it
      // transactionally through the same StopStringController the ordinary path uses, so it can
      // draft and verify normally. result.done still does the work of preventing a redraft after a
      // match: it is true for any committed StopString result exactly like any other finish
      // reason, so this check below already skips proposing a new draft block for it with no
      // stop-specific condition needed.
      // MTP is intentionally unavailable for scoped turns: its chained proposals may cross
      // an opener before the target can switch to the grammar cursor.
      if (!result.token_appended || result.done || entry.request->HasDelimitedGuidance() ||
          entry.request->DraftTokenValidationError() ||
          max_draft_tokens == 0) {
        continue;
      }

      Feed feed;
      feed.target = entry.request;
      const size_t accepted = entry.request->AcceptedDraftTokenCount();
      if (accepted > entry.draft_token_count) {
        throw std::logic_error("MTP preparation observed more accepted drafts than the target planned.");
      }
      const auto staged_drafts = entry.request->StagedDraftTokens();
      feed.tokens.insert(feed.tokens.end(), staged_drafts.begin(),
                         staged_drafts.begin() + static_cast<ptrdiff_t>(accepted));
      feed.tokens.push_back(result.token);
      feed.target_hidden_row = entry.packed_token_offset +
                               (entry.draft_token_count == 0
                                    ? entry.unprocessed_token_count - 1
                                    : 0);
      feed.max_draft_tokens = max_draft_tokens;

      const auto existing = mtp_requests_.find(entry.request.get());
      if (existing != mtp_requests_.end()) {
        feed.shadow = existing->second;
        feed.shadow->SaveStateForTransaction();
        checkpointed_shadows.push_back(feed.shadow);
        feed.shadow->AppendTokensForAuxiliaryDecoder(feed.tokens);
      } else {
        feed.shadow = Request::CreateAuxiliaryDecoderRequest(
            *mtp_model_, entry.request->MaxSessionTokens(),
            abandonment_pending_, shared_from_this(), feed.tokens);
        feed.newly_created = true;
      }
      total_rows += feed.tokens.size();
      feeds.push_back(std::move(feed));
    }
  } catch (...) {
    rollback_setup_and_rethrow(std::current_exception());
  }
  if (feeds.empty()) {
    return nullptr;
  }

  std::unique_ptr<MtpStep> step;
  try {
    step = std::make_unique<MtpStep>();
    step->plan.transaction_id = target_plan.transaction_id;
    step->plan.scheduled_request_limit = feeds.size();
    step->plan.token_count = total_rows;
    step->target_requests.reserve(feeds.size());
    step->newly_created.reserve(feeds.size());
    step->drafts.resize(feeds.size());

    size_t packed_offset = 0;
    for (const auto& feed : feeds) {
      const size_t token_count = feed.tokens.size();
      const size_t processed = static_cast<size_t>(feed.shadow->ProcessedSequenceLength());
      step->plan.requests.push_back(RequestStepPlan{
          feed.shadow,
          feed.shadow.get(),
          feed.shadow->CurrentSequenceLength(),
          token_count,
          0,
          packed_offset,
          packed_offset + token_count - 1,
          processed + token_count,
          static_cast<size_t>(feed.shadow->CurrentSequenceLength()) +
              feed.max_draft_tokens - 1,
          feed.shadow->IsPrefill(),
          feed.newly_created,
      });
      step->target_requests.push_back(feed.target);
      step->newly_created.push_back(feed.newly_created);
      packed_offset += token_count;
    }
    // One captured graph bakes in every tensor shape it was recorded with, so a step qualifies only
    // when each request contributes the same number of tokens.
    const size_t uniform_token_count =
        step->plan.requests.empty() ? 0 : step->plan.requests.front().unprocessed_token_count;
    step->plan.graph_capture_eligible =
        !step->plan.requests.empty() && uniform_token_count != 0 &&
        std::all_of(
            step->plan.requests.begin(), step->plan.requests.end(),
            [uniform_token_count](const RequestStepPlan& entry) {
              return !entry.is_prefill && entry.unprocessed_token_count == uniform_token_count;
            });
  } catch (...) {
    rollback_setup_and_rethrow(std::current_exception());
  }

  std::exception_ptr lifetime_fence_error;
  try {
    const auto planning = mtp_cache_manager_->PlanStepResources(step->plan);
    if (!planning.executable || step->plan.requests.size() != feeds.size()) {
      throw std::runtime_error("The MTP cache could not reserve every target-committed suffix.");
    }
    step->reservation = mtp_cache_manager_->ReserveStep(step->plan);

    const size_t max_draft_tokens = std::max_element(
                                        feeds.begin(), feeds.end(),
                                        [](const Feed& left, const Feed& right) {
                                          return left.max_draft_tokens < right.max_draft_tokens;
                                        })
                                        ->max_draft_tokens;
    const auto& indexshare = mtp_model_->index_share_config_;
    const bool use_indexshare = indexshare.base_capacity > 0;
    if (use_indexshare && max_draft_tokens > static_cast<size_t>(indexshare.max_draft_tokens)) {
      throw std::logic_error("MTP draft budget exceeds the IndexShare model's exported capacity.");
    }
    auto& selection_buffers = mtp_indexshare_buffers_;
    const size_t selection_capacity = static_cast<size_t>(indexshare.base_capacity);
    const size_t output_capacity = use_indexshare ? selection_capacity + indexshare.max_draft_tokens - 1 : 0;
    if (use_indexshare && selection_buffers.max_batch == 0) {
      const size_t max_batch = mtp_model_->config_->engine.dynamic_batching->max_batch_size;
      const size_t max_extend_rows = max_batch * (static_cast<size_t>(indexshare.max_draft_tokens) + 1);
      auto* device = mtp_model_->p_device_inputs_;
      selection_buffers.extend_indices = device->Allocate<int32_t>(max_extend_rows * output_capacity);
      selection_buffers.extend_counts = device->Allocate<int32_t>(max_extend_rows);
      selection_buffers.indices = device->Allocate<int32_t>(max_batch * selection_capacity);
      selection_buffers.counts = device->Allocate<int32_t>(max_batch);
      selection_buffers.capture_ends = device->Allocate<int32_t>(max_batch);
      selection_buffers.extend_row_indices = device->Allocate<int32_t>(max_extend_rows);
      selection_buffers.row_indices.resize(indexshare.max_draft_tokens - 1);
      for (auto& rows : selection_buffers.row_indices) rows = device->Allocate<int32_t>(max_batch);
      selection_buffers.status = device->Allocate<int32_t>(max_batch * std::max(1, indexshare.max_draft_tokens - 1) +
                                                           max_extend_rows);
      {
        const size_t stages = static_cast<size_t>(indexshare.max_draft_tokens - 1);
        selection_buffers.projection_rows = device->Allocate<int64_t>(max_extend_rows);
        auto projection_host = selection_buffers.projection_rows.CpuSpan();
        std::iota(projection_host.begin(), projection_host.end(), int64_t{0});
        selection_buffers.projection_rows.CopyCpuToDevice();
        selection_buffers.stage_projection_rows.resize(stages);
        selection_buffers.range_starts.resize(stages);
        selection_buffers.range_ends.resize(stages);
        selection_buffers.stage_capture_counts.resize(stages);
        selection_buffers.stage_state_inputs.resize(stages);
        selection_buffers.stage_state_outputs.resize(stages);
        selection_buffers.stage_state_updates.resize(stages);
        selection_buffers.stage_slots.resize(stages);
        selection_buffers.stage_bindings.resize(stages);
        for (size_t stage = 0; stage < stages; ++stage) {
          selection_buffers.stage_projection_rows[stage] = device->Allocate<int64_t>(max_batch);
          auto rows = selection_buffers.stage_projection_rows[stage].CpuSpan();
          std::iota(rows.begin(), rows.end(), int64_t{0});
          selection_buffers.stage_projection_rows[stage].CopyCpuToDevice();
          selection_buffers.range_starts[stage] = device->Allocate<int32_t>(max_batch);
          selection_buffers.range_ends[stage] = device->Allocate<int32_t>(max_batch);
          selection_buffers.stage_capture_counts[stage] = device->Allocate<int32_t>(max_batch);
          selection_buffers.stage_capture_counts[stage].Zero();
        }
        selection_buffers.stage_indices = device->Allocate<int32_t>(stages * max_batch * output_capacity);
        selection_buffers.stage_counts = device->Allocate<int32_t>(stages * max_batch);
      }
      selection_buffers.max_batch = max_batch;
    }
    if (use_indexshare) {
      if (feeds.size() > selection_buffers.max_batch || total_rows > selection_buffers.extend_counts.size()) {
        throw std::runtime_error("IndexShare feed exceeds its persistent buffer capacity.");
      }
      selection_buffers.status.Zero();
    }
    const auto cached_view = [&](void* data, size_t bytes, std::span<const int64_t> shape,
                                 ONNXTensorElementDataType type, const OrtMemoryInfo& memory) {
      const auto found = selection_buffers.views.find(IndexShareBuffers::ViewLookup{data, type, shape});
      if (found != selection_buffers.views.end()) return found->second.get();
      auto tensor = OrtValue::CreateTensor(memory, data, bytes, shape, type);
      auto* result = tensor.get();
      selection_buffers.views.emplace(
          IndexShareBuffers::ViewKey{data, type, {shape.begin(), shape.end()}}, std::move(tensor));
      return result;
    };
    const auto selection_view = [&](DeviceSpan<int32_t> values, std::initializer_list<int64_t> shape) {
      return cached_view(values.Span().data(), values.size() * sizeof(int32_t),
                         {shape.begin(), shape.size()}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                         mtp_model_->p_device_inputs_->GetAllocator().GetInfo());
    };
    const auto projection_view = [&](DeviceSpan<int64_t> values) {
      const std::array<int64_t, 1> shape{static_cast<int64_t>(values.size())};
      return cached_view(values.Span().data(), values.size() * sizeof(int64_t), shape,
                         ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, mtp_model_->p_device_inputs_->GetAllocator().GetInfo());
    };
    const auto mode_view = [&](bool reuse) {
      auto memory = OrtMemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      const std::array<int64_t, 1> shape{1};
      return cached_view(&selection_buffers.modes[reuse ? 1 : 0], sizeof(int32_t), shape,
                         ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, *memory);
    };
    const auto assign_extra_layout = [&](ExecutionContext& execution, size_t stage, size_t batch) {
      // Only the pool can promise the lifetime/layout of the extend step's original fixed tensors.
      if (!execution.fixed_state_bindings.empty() && execution.fixed_state_binding_key == 0) return;
      const std::array<size_t, 6> key{
          stage, batch, total_rows, execution.fixed_state_binding_key,
          execution.fixed_state_binding_domain, static_cast<size_t>(execution.indexshare_decode)};
      auto& layout = selection_buffers.extra_layouts[key];
      if (!layout) {
        auto new_layout = std::make_unique<IndexShareBuffers::ExtraBindingLayout>();
        auto& addresses = new_layout->tensor_addresses;
        const auto record_tensor = [&](OrtValue* tensor) {
          addresses.push_back(tensor ? tensor->GetTensorMutableData<void>() : nullptr);
        };
        for (auto* tensor : execution.extra_inputs) record_tensor(tensor);
        for (auto* tensor : execution.extra_outputs) record_tensor(tensor);
        for (const auto& binding : execution.fixed_state_bindings) {
          record_tensor(binding.input);
          record_tensor(binding.output);
          record_tensor(binding.state_update_value);
          record_tensor(binding.state_update_capture_count);
          record_tensor(binding.state_update_active);
          record_tensor(binding.state_update_capsule);
          record_tensor(binding.pending_count);
          record_tensor(binding.pending_value);
          record_tensor(binding.pending_capsule);
        }
        layout = std::move(new_layout);
      }
      execution.extra_binding_layout_key = reinterpret_cast<size_t>(layout.get());
    };
    bool device_draft_chain =
        max_draft_tokens > 1 && mtp_model_->p_device_->GetType() == DeviceType::CUDA;
    DeviceSpan<int32_t> device_drafts;
    DeviceSpan<int32_t> device_chain_inputs;
    if (device_draft_chain) {
      const size_t draft_capacity = feeds.size() * max_draft_tokens;
      if (mtp_device_drafts_.size() < draft_capacity) {
        mtp_device_drafts_ = mtp_model_->p_device_->Allocate<int32_t>(draft_capacity);
      }
      if (mtp_device_chain_inputs_.size() < feeds.size()) {
        mtp_device_chain_inputs_ = mtp_model_->p_device_->Allocate<int32_t>(feeds.size());
      }
      device_drafts = mtp_device_drafts_.subspan(0, draft_capacity);
      device_chain_inputs = mtp_device_chain_inputs_.subspan(0, feeds.size());
    }
    std::vector<std::vector<size_t>> device_stage_feed_indices;
    device_stage_feed_indices.reserve(max_draft_tokens);

    const auto materialize_device_drafts = [&]() {
      auto draft_ids = device_drafts.CopyDeviceToCpu();
      for (size_t stage = 0; stage < device_stage_feed_indices.size(); ++stage) {
        const auto& feed_indices = device_stage_feed_indices[stage];
        for (size_t row = 0; row < feed_indices.size(); ++row) {
          step->drafts[feed_indices[row]].push_back(
              draft_ids[stage * feeds.size() + row]);
        }
      }
    };

    std::unique_ptr<Tensor> feedback_hidden;
    std::vector<std::unique_ptr<ScheduledRequests>> pending_device_requests;
    pending_device_requests.reserve(max_draft_tokens - 1);
    std::vector<std::unique_ptr<Tensor>> pending_device_inputs;
    pending_device_inputs.reserve(max_draft_tokens - 1);
    struct ChainFixedState {
      std::vector<FixedStateSlotHandle> handles;
      std::vector<FixedStateBinding> bindings;
    };
    std::vector<ChainFixedState> pending_fixed_states;
    pending_fixed_states.reserve(max_draft_tokens - 1);
    Tensor packed_hidden_states{mtp_model_->p_device_inputs_, hidden_type};
    ScheduledRequests mtp_requests{step->plan, mtp_model_, nullptr, nullptr};
    MtpFailureFence step_fence{mtp_model_->p_device_scoring_, lifetime_fence_error};
    const std::array<int64_t, 2> packed_hidden_shape{
        static_cast<int64_t>(total_rows), hidden_size};
    packed_hidden_states.CreateTensor(packed_hidden_shape);
    const size_t row_bytes = static_cast<size_t>(hidden_size) * Ort::SizeOf(hidden_type);
    auto source_bytes = target_hidden_states->GetByteSpan();
    auto destination_bytes = packed_hidden_states.GetByteSpan();
    size_t destination_row = 0;
    for (const auto& feed : feeds) {
      const size_t row_count = feed.tokens.size();
      destination_bytes.subspan(destination_row * row_bytes, row_count * row_bytes)
          .CopyFrom(source_bytes.subspan(feed.target_hidden_row * row_bytes,
                                         row_count * row_bytes));
      destination_row += row_count;
    }

    ExecutionContext context{&step->plan};
    context.cache_reservation = step->reservation->PagedReservation();
    context.fixed_state_slots = step->reservation->FixedStateSlots();
    context.fixed_state_bindings = step->reservation->FixedStateBindings();
    context.fixed_state_staging_bytes = step->reservation->FixedStateStagingBytes();
    if (auto* fixed_reservation = step->reservation->FixedReservation()) {
      context.fixed_state_binding_key = fixed_reservation->BindingLayoutKey();
    }
    context.hidden_states_input = packed_hidden_states.GetOrtTensor();
    std::array<OrtValue*, 2> selection_outputs{};
    const std::array<const char*, 7> packed_selection_input_names{
        "mode", "projection_rows", indexshare.indices_input.c_str(), indexshare.counts_input.c_str(),
        "base_row_indices", "range_starts", "range_ends"};
    const std::array<const char*, 3> packed_selection_output_names{
        indexshare.indices_output.c_str(), indexshare.counts_output.c_str(), indexshare.status_output.c_str()};
    std::array<OrtValue*, 7> packed_extend_inputs{};
    std::array<OrtValue*, 3> packed_extend_outputs{};
    if (use_indexshare) {
      context.decoder_session = mtp_model_->session_decoder_.get();
      {
        const int64_t cached_rows = static_cast<int64_t>(selection_buffers.max_batch);
        packed_extend_inputs = {
            mode_view(false), projection_view(selection_buffers.projection_rows.subspan(0, total_rows)),
            selection_view(selection_buffers.indices, {cached_rows, static_cast<int64_t>(selection_capacity)}),
            selection_view(selection_buffers.counts, {cached_rows}),
            selection_view(selection_buffers.extend_row_indices.subspan(0, 0), {0}),
            selection_view(selection_buffers.capture_ends.subspan(0, 0), {0}),
            selection_view(selection_buffers.capture_ends.subspan(0, 0), {0})};
        context.extra_input_names = packed_selection_input_names;
        context.extra_inputs = packed_extend_inputs;
      }
      selection_outputs = {
          selection_view(selection_buffers.extend_indices.subspan(0, total_rows * output_capacity),
                         {static_cast<int64_t>(total_rows), static_cast<int64_t>(output_capacity)}),
          selection_view(selection_buffers.extend_counts.subspan(0, total_rows), {static_cast<int64_t>(total_rows)})};
      {
        packed_extend_outputs = {selection_outputs[0], selection_outputs[1],
                                 selection_view(selection_buffers.status.subspan(0, total_rows),
                                                {static_cast<int64_t>(total_rows)})};
        context.extra_output_names = packed_selection_output_names;
        context.extra_outputs = packed_extend_outputs;
      }
      assign_extra_layout(context, 0, feeds.size());
    }
    if (device_draft_chain) {
      context.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
    mtp_model_executor_->Decode(mtp_requests, context);
    ++speculative_stats_.draft_forward_passes;
    if (use_indexshare) {
      auto capture_end_host = selection_buffers.capture_ends.CpuSpan();
      for (size_t row = 0; row < feeds.size(); ++row) {
        const auto& entry = step->plan.requests[row];
        if (entry.target_cache_slots >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::runtime_error("IndexShare capture position must fit int32 with room for the next query.");
        }
        capture_end_host[row] = static_cast<int32_t>(entry.target_cache_slots);
        selection_buffers.indices.subspan(row * selection_capacity, selection_capacity).CopyFrom(selection_buffers.extend_indices.subspan(entry.logits_row_index * output_capacity, selection_capacity));
        selection_buffers.counts.subspan(row, 1).CopyFrom(
            selection_buffers.extend_counts.subspan(entry.logits_row_index, 1));
      }
      selection_buffers.capture_ends.CopyCpuToDevice();
    }
    auto logits = mtp_requests.ProcessLogits();
    device_draft_chain =
        device_draft_chain &&
        TryGreedyTokensToDevice(
            mtp_model_, logits, device_drafts.subspan(0, feeds.size()));
    std::vector<int32_t> first_drafts;
    if (device_draft_chain) {
      std::vector<size_t> first_stage_feed_indices;
      first_stage_feed_indices.reserve(feeds.size());
      for (size_t i = 0; i < feeds.size(); ++i) {
        first_stage_feed_indices.push_back(i);
      }
      device_stage_feed_indices.push_back(std::move(first_stage_feed_indices));
    } else {
      first_drafts = GreedyTokens(mtp_model_, logits);
    }
    for (size_t i = 0; i < feeds.size(); ++i) {
      step->drafts[i].reserve(feeds[i].max_draft_tokens);
      if (!device_draft_chain) {
        step->drafts[i].push_back(first_drafts[i]);
      }
      step->plan.requests[i].request->CommitAuxiliaryDecoderStep();
    }

    const auto copy_hidden_rows = [&](Tensor& source,
                                      std::span<const size_t> source_rows) {
      auto destination = std::make_unique<Tensor>(mtp_model_->p_device_inputs_, hidden_type);
      MtpFailureFence copy_fence{mtp_model_->p_device_scoring_, lifetime_fence_error};
      const std::array<int64_t, 2> shape{
          static_cast<int64_t>(source_rows.size()), hidden_size};
      destination->CreateTensor(shape);
      const size_t row_bytes = static_cast<size_t>(hidden_size) * Ort::SizeOf(hidden_type);
      auto source_bytes = source.GetByteSpan();
      auto destination_bytes = destination->GetByteSpan();
      for (size_t row = 0; row < source_rows.size(); ++row) {
        destination_bytes.subspan(row * row_bytes, row_bytes)
            .CopyFrom(source_bytes.subspan(source_rows[row] * row_bytes, row_bytes));
      }
      return destination;
    };

    std::vector<size_t> active_feed_indices;
    std::vector<size_t> previous_stage_rows(feeds.size());
    std::vector<size_t> feedback_rows;
    for (size_t i = 0; i < feeds.size(); ++i) {
      previous_stage_rows[i] = i;
      if (feeds[i].max_draft_tokens > 1) {
        active_feed_indices.push_back(i);
        feedback_rows.push_back(step->plan.requests[i].logits_row_index);
      }
    }
    if (!active_feed_indices.empty()) {
      Tensor* head_hidden = mtp_requests.HiddenStates();
      if (!head_hidden ||
          head_hidden->GetShape() !=
              std::vector<int64_t>{static_cast<int64_t>(total_rows), hidden_size}) {
        throw std::runtime_error(
            "Chained MTP drafts require one configured head hidden-state output row per input token.");
      }
      feedback_hidden = copy_hidden_rows(*head_hidden, feedback_rows);
    }

    for (size_t draft_index = 1; !active_feed_indices.empty(); ++draft_index) {
      StepPlan chain_plan;
      chain_plan.transaction_id = target_plan.transaction_id;
      chain_plan.scheduled_request_limit = active_feed_indices.size();
      chain_plan.token_count = active_feed_indices.size();
      chain_plan.proposed_block_table_columns = step->plan.proposed_block_table_columns;
      chain_plan.graph_capture_eligible = true;
      chain_plan.requests.reserve(active_feed_indices.size());
      DeviceSpan<int32_t> packed_device_inputs;
      if (device_draft_chain) {
        packed_device_inputs = device_chain_inputs.subspan(0, active_feed_indices.size());
      }
      for (size_t row = 0; row < active_feed_indices.size(); ++row) {
        const size_t feed_index = active_feed_indices[row];
        auto& shadow = feeds[feed_index].shadow;
        if (device_draft_chain) {
          auto token = packed_device_inputs.subspan(row, 1);
          token.CopyFrom(device_drafts.subspan(
              (draft_index - 1) * feeds.size() + previous_stage_rows[feed_index], 1));
          shadow->AppendTokensForAuxiliaryDecoder(token);
        } else {
          const std::array<int32_t, 1> token{step->drafts[feed_index].back()};
          shadow->AppendTokensForAuxiliaryDecoder(token);
        }
        const size_t processed = static_cast<size_t>(shadow->ProcessedSequenceLength());
        chain_plan.requests.push_back(RequestStepPlan{
            shadow,
            shadow.get(),
            shadow->CurrentSequenceLength(),
            1,
            0,
            chain_plan.requests.size(),
            chain_plan.requests.size(),
            processed + 1,
            step->plan.requests[feed_index].whole_sequence_cache_slots,
            false,
            false,
        });
      }

      auto chain_requests = std::make_unique<ScheduledRequests>(
          chain_plan, mtp_model_, nullptr, nullptr);
      MtpFailureFence stage_fence{mtp_model_->p_device_scoring_, lifetime_fence_error};
      ExecutionContext chain_context{&chain_plan};
      chain_context.cache_reservation = step->reservation->PagedReservation();
      if (!use_indexshare) {
        const auto source_bindings = pending_fixed_states.empty()
                                         ? step->reservation->FixedStateBindings()
                                         : std::span<const FixedStateBinding>{pending_fixed_states.back().bindings};
        pending_fixed_states.emplace_back();
        auto& chain_state = pending_fixed_states.back();
        const auto reserved_handles = step->reservation->FixedStateSlots();
        if (!reserved_handles.empty()) {
          for (const size_t feed_index : active_feed_indices) {
            chain_state.handles.push_back(reserved_handles[feed_index]);
          }
        }
        const size_t input_bank = (draft_index - 1) % 2;
        size_t binding_index = 0;
        const bool initialize_buffers = mtp_chain_state_.buffers.empty();
        std::vector<MtpChainState::Banks> new_buffers;
        std::vector<MtpChainState::Banks> new_views;
        MtpFailureFence bank_fence{mtp_model_->p_device_scoring_, lifetime_fence_error};
        auto& buffers = initialize_buffers ? new_buffers : mtp_chain_state_.buffers;
        auto& cached_views = mtp_chain_state_.views[active_feed_indices.size()];
        const bool initialize_views = cached_views.empty();
        auto& views = initialize_views ? new_views : cached_views;
        if ((!initialize_buffers && buffers.size() != source_bindings.size()) ||
            (!initialize_views && views.size() != source_bindings.size())) {
          throw std::logic_error("Chained MTP fixed state binding count changed.");
        }
        for (const auto& binding : source_bindings) {
          const auto info = binding.output->GetTensorTypeAndShapeInfo();
          auto shape = info->GetShape();
          if (shape.empty() || shape.front() <= 0) {
            throw std::logic_error("Chained MTP fixed state requires a nonempty batch dimension.");
          }
          auto source = ByteWrapTensor(*mtp_model_->p_device_inputs_, *binding.output);
          const size_t source_rows = static_cast<size_t>(shape.front());
          const size_t fixed_state_row_bytes = source.size() / source_rows;
          if (initialize_buffers) {
            const size_t capacity = mtp_cache_manager_->MaxBatchSize();
            shape.front() = static_cast<int64_t>(capacity);
            MtpChainState::Banks banks;
            for (auto& bank : banks) {
              bank = OrtValue::CreateTensor(mtp_model_->p_device_inputs_->GetAllocator(),
                                            shape, info->GetElementType());
            }
            buffers.push_back(std::move(banks));
          }
          const auto& banks = buffers[binding_index];
          const auto bank_info = banks.front()->GetTensorTypeAndShapeInfo();
          const auto bank_shape = bank_info->GetShape();
          if (bank_info->GetElementType() != info->GetElementType() ||
              bank_shape.size() != shape.size() ||
              !std::equal(shape.begin() + 1, shape.end(), bank_shape.begin() + 1) ||
              active_feed_indices.size() > static_cast<size_t>(bank_shape.front())) {
            throw std::logic_error("Chained MTP fixed state exceeds its persistent layout.");
          }
          if (initialize_views) {
            shape.front() = static_cast<int64_t>(active_feed_indices.size());
            MtpChainState::Banks row_views;
            for (size_t bank = 0; bank < banks.size(); ++bank) {
              row_views[bank] = OrtValue::CreateTensor(
                  banks[bank]->GetTensorMemoryInfo(), banks[bank]->GetTensorMutableData<void>(),
                  fixed_state_row_bytes * active_feed_indices.size(), shape, info->GetElementType());
            }
            views.push_back(std::move(row_views));
          }
          auto* input = views[binding_index][input_bank].get();
          auto* output = views[binding_index][input_bank ^ 1].get();
          auto destination = ByteWrapTensor(*mtp_model_->p_device_inputs_, *input);
          for (size_t row = 0; row < active_feed_indices.size(); ++row) {
            const size_t source_row = previous_stage_rows[active_feed_indices[row]];
            if (source_row >= source_rows) {
              throw std::logic_error("Chained MTP fixed state row is out of range.");
            }
            if (binding.output != input) {
              destination.subspan(row * fixed_state_row_bytes, fixed_state_row_bytes)
                  .CopyFrom(source.subspan(source_row * fixed_state_row_bytes, fixed_state_row_bytes));
            } else if (source_row != row) {
              throw std::logic_error("Chained MTP aliased rows must retain their order.");
            }
          }
          auto chain_binding = binding;
          chain_binding.input = input;
          chain_binding.output = output;
          chain_state.bindings.push_back(chain_binding);
          ++binding_index;
        }
        if (initialize_buffers) {
          mtp_chain_state_.buffers = std::move(new_buffers);
        }
        if (initialize_views) {
          cached_views = std::move(new_views);
        }
        chain_context.fixed_state_slots = chain_state.handles;
        chain_context.fixed_state_bindings = chain_state.bindings;
        if (!chain_state.bindings.empty()) {
          chain_context.fixed_state_binding_domain = input_bank + 1;
        }
      }
      chain_context.fixed_state_staging_bytes = step->reservation->FixedStateStagingBytes();
      if (auto* fixed_reservation = step->reservation->FixedReservation()) {
        chain_context.fixed_state_binding_key = fixed_reservation->BindingLayoutKey();
      }
      chain_context.hidden_states_input = feedback_hidden->GetOrtTensor();
      std::array<OrtValue*, 7> packed_stage_inputs{};
      std::array<OrtValue*, 3> packed_stage_outputs{};
      if (use_indexshare) {
        auto stage_rows = selection_buffers.row_indices[draft_index - 1];
        auto row_host = stage_rows.CpuSpan();
        for (size_t row = 0; row < active_feed_indices.size(); ++row) {
          const size_t feed_index = active_feed_indices[row];
          if (feed_index > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("IndexShare row index exceeds int32.");
          }
          row_host[row] = static_cast<int32_t>(feed_index);
        }
        stage_rows.CopyCpuToDevice();
        const int64_t cached_rows = static_cast<int64_t>(selection_buffers.max_batch);
        const int64_t query_count = static_cast<int64_t>(active_feed_indices.size());
        chain_context.decoder_session = mtp_model_->session_decoder_.get();
        {
          const size_t stage = draft_index - 1;
          auto& stage_slots = selection_buffers.stage_slots[stage];
          auto& stage_bindings = selection_buffers.stage_bindings[stage];
          stage_slots.clear();
          const bool reuse = indexshare.enabled;
          const size_t merge_queries = reuse ? active_feed_indices.size() : 0;
          auto starts_host = selection_buffers.range_starts[stage].CpuSpan();
          auto ends_host = selection_buffers.range_ends[stage].CpuSpan();
          auto capture_host = selection_buffers.capture_ends.CpuSpan();
          for (size_t row = 0; row < active_feed_indices.size(); ++row) {
            const auto end = chain_plan.requests[row].target_cache_slots;
            if (end > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
              throw std::runtime_error("IndexShare range end exceeds int32.");
            }
            starts_host[row] = capture_host[active_feed_indices[row]];
            ends_host[row] = static_cast<int32_t>(end);
          }
          selection_buffers.range_starts[stage].CopyCpuToDevice();
          selection_buffers.range_ends[stage].CopyCpuToDevice();
          packed_stage_inputs = {
              mode_view(reuse), projection_view(selection_buffers.stage_projection_rows[stage].subspan(0, reuse ? 0 : active_feed_indices.size())),
              selection_view(selection_buffers.indices, {cached_rows, static_cast<int64_t>(selection_capacity)}),
              selection_view(selection_buffers.counts, {cached_rows}),
              selection_view(stage_rows.subspan(0, merge_queries), {static_cast<int64_t>(merge_queries)}),
              selection_view(selection_buffers.range_starts[stage].subspan(0, merge_queries), {static_cast<int64_t>(merge_queries)}),
              selection_view(selection_buffers.range_ends[stage].subspan(0, merge_queries), {static_cast<int64_t>(merge_queries)})};
          packed_stage_outputs = {
              selection_view(selection_buffers.stage_indices.subspan(stage * selection_buffers.max_batch * output_capacity,
                                                                     active_feed_indices.size() * output_capacity),
                             {query_count, static_cast<int64_t>(output_capacity)}),
              selection_view(selection_buffers.stage_counts.subspan(stage * selection_buffers.max_batch, active_feed_indices.size()), {query_count}),
              selection_view(selection_buffers.status.subspan(selection_buffers.extend_counts.size() + stage * selection_buffers.max_batch,
                                                              active_feed_indices.size()),
                             {query_count})};
          chain_context.indexshare_decode = reuse;
          chain_context.extra_input_names = packed_selection_input_names;
          chain_context.extra_inputs = packed_stage_inputs;
          chain_context.extra_output_names = packed_selection_output_names;
          chain_context.extra_outputs = packed_stage_outputs;

          if (!context.fixed_state_slots.empty()) {
            for (size_t feed_index : active_feed_indices) stage_slots.push_back(context.fixed_state_slots[feed_index]);
          }
          stage_bindings.assign(context.fixed_state_bindings.begin(), context.fixed_state_bindings.end());
          auto& state_inputs = selection_buffers.stage_state_inputs[stage];
          auto& state_outputs = selection_buffers.stage_state_outputs[stage];
          auto& state_updates = selection_buffers.stage_state_updates[stage];
          state_inputs.resize(stage_bindings.size());
          state_outputs.resize(stage_bindings.size());
          state_updates.resize(stage_bindings.size());
          const auto state_view = [&](DeviceSpan<uint8_t>& buffer, OrtValue& geometry) {
            auto info = geometry.GetTensorTypeAndShapeInfo();
            auto shape = info->GetShape();
            const size_t row_bytes = info->GetElementCount() / static_cast<size_t>(shape[0]) * Ort::SizeOf(info->GetElementType());
            if (buffer.size() == 0) buffer = mtp_model_->p_device_inputs_->Allocate<uint8_t>(selection_buffers.max_batch * row_bytes);
            shape[0] = query_count;
            return cached_view(buffer.Span().data(), active_feed_indices.size() * row_bytes,
                               shape, info->GetElementType(), mtp_model_->p_device_inputs_->GetAllocator().GetInfo());
          };
          for (size_t state_binding_index = 0; state_binding_index < stage_bindings.size(); ++state_binding_index) {
            auto& binding = stage_bindings[state_binding_index];
            if (binding.pending_count) {
              throw std::logic_error("IndexShare MTP does not support deferred state updates.");
            }
            const auto& original = context.fixed_state_bindings[state_binding_index];
            binding.input = state_view(state_inputs[state_binding_index], *original.input);
            binding.output = state_view(state_outputs[state_binding_index], *original.output);
            auto source = draft_index == 1
                              ? ByteWrapTensor(*mtp_model_->p_device_inputs_, *original.output)
                              : selection_buffers.stage_state_outputs[stage - 1][state_binding_index];
            const size_t state_row_bytes = state_inputs[state_binding_index].size() / selection_buffers.max_batch;
            for (size_t row = 0; row < active_feed_indices.size(); ++row) {
              const size_t source_row = draft_index == 1 ? active_feed_indices[row] : previous_stage_rows[active_feed_indices[row]];
              state_inputs[state_binding_index].subspan(row * state_row_bytes, state_row_bytes).CopyFrom(source.subspan(source_row * state_row_bytes, state_row_bytes));
            }
            if (binding.state_update_capacity != 0) {
              binding.state_update_capture_count = selection_view(selection_buffers.stage_capture_counts[stage].subspan(0, active_feed_indices.size()), {query_count});
              if (binding.state_update_active) binding.state_update_active = packed_extend_inputs[0];
              if (binding.state_update_value) binding.state_update_value = state_view(state_updates[state_binding_index], *original.state_update_value);
              if (binding.state_update_capsule) throw std::runtime_error("IndexShare MTP supports indexer state, not recurrent capsules.");
            }
          }
          if (!stage_bindings.empty()) {
            OrtValue* capture_count = nullptr;
            for (auto& binding : stage_bindings) {
              if (binding.state_update_capture_count) {
                if (!capture_count) capture_count = binding.state_update_capture_count;
                binding.state_update_capture_count = capture_count;
              }
            }
          }
          chain_context.fixed_state_slots = stage_slots;
          chain_context.fixed_state_bindings = stage_bindings;
          // IndexShare uses a distinct persistent allocation for each stage, not the generic banks.
          chain_context.fixed_state_binding_domain = draft_index + 2;
          assign_extra_layout(chain_context, draft_index, active_feed_indices.size());
        }
      }
      if (device_draft_chain) {
        chain_context.input_ids = packed_device_inputs;
        chain_context.run_options->AddConfigEntry(
            "disable_synchronize_execution_providers", "1");
      }
      mtp_model_executor_->Decode(*chain_requests, chain_context);
      ++speculative_stats_.draft_forward_passes;
      auto chain_logits = chain_requests->ProcessLogits();
      bool stage_on_device = false;
      if (device_draft_chain) {
        stage_on_device = TryGreedyTokensToDevice(
            mtp_model_, chain_logits,
            device_drafts.subspan(
                draft_index * feeds.size(), active_feed_indices.size()));
      }
      std::vector<int32_t> chain_drafts;
      if (stage_on_device) {
        device_stage_feed_indices.push_back(active_feed_indices);
      } else {
        if (device_draft_chain) {
          materialize_device_drafts();
          device_draft_chain = false;
        }
        chain_drafts = GreedyTokens(mtp_model_, chain_logits);
      }
      for (size_t row = 0; row < active_feed_indices.size(); ++row) {
        const size_t feed_index = active_feed_indices[row];
        if (!device_draft_chain) {
          step->drafts[feed_index].push_back(chain_drafts[row]);
        }
        feeds[feed_index].shadow->CommitAuxiliaryDecoderStep();
        previous_stage_rows[feed_index] = row;
      }

      std::vector<size_t> next_active_feed_indices;
      std::vector<size_t> next_feedback_rows;
      for (size_t row = 0; row < active_feed_indices.size(); ++row) {
        if (feeds[active_feed_indices[row]].max_draft_tokens > draft_index + 1) {
          next_active_feed_indices.push_back(active_feed_indices[row]);
          next_feedback_rows.push_back(row);
        }
      }
      if (!next_active_feed_indices.empty()) {
        Tensor* head_hidden = chain_requests->HiddenStates();
        if (!head_hidden ||
            head_hidden->GetShape() !=
                std::vector<int64_t>{static_cast<int64_t>(active_feed_indices.size()),
                                     hidden_size}) {
          throw std::runtime_error(
              "Chained MTP hidden-state output does not match the active request batch.");
        }
        auto next_feedback_hidden =
            copy_hidden_rows(*head_hidden, next_feedback_rows);
        MtpFailureFence feedback_fence{mtp_model_->p_device_scoring_, lifetime_fence_error};
        pending_device_inputs.push_back(std::move(feedback_hidden));
        feedback_hidden = std::move(next_feedback_hidden);
      }
      pending_device_requests.push_back(std::move(chain_requests));
      active_feed_indices = std::move(next_active_feed_indices);
    }

    if (device_draft_chain) {
      materialize_device_drafts();
    }
    // Also fence feedback copies if ArgMax fell back to the host partway through the chain.
    mtp_model_->p_device_scoring_->Synchronize();

    if (use_indexshare) {
      const auto status = selection_buffers.status.CopyDeviceToCpu();
      if (std::any_of(status.begin(), status.end(), [](int32_t value) { return value != 0; })) {
        throw std::runtime_error("IndexShare indexer merge failed; tentative drafts were not published.");
      }
    }

    for (size_t i = 0; i < feeds.size(); ++i) {
      feeds[i].shadow->RewindAuxiliaryDecoderTo(
          static_cast<size_t>(step->plan.requests[i].target_cache_slots));
    }
    for (size_t i = 0; i < step->plan.requests.size(); ++i) {
      if (step->newly_created[i]) {
        mtp_requests_.emplace(step->target_requests[i].get(),
                              step->plan.requests[i].request);
      }
    }
  } catch (...) {
    const auto preparation_error = std::current_exception();
    try {
      RollbackMtpStep(*step);
      if (lifetime_fence_error) std::rethrow_exception(lifetime_fence_error);
    } catch (...) {
      auto message = AddExceptionCause(
          "MTP step preparation failed.", preparation_error);
      message = AddExceptionCause(
          std::move(message) + " MTP rollback also failed.",
          std::current_exception());
      throw MtpRollbackError(std::move(message));
    }
    std::rethrow_exception(preparation_error);
  }
  return step;
}

void Engine::RollbackMtpStep(MtpStep& step) {
  std::exception_ptr rollback_error;
  try {
    mtp_model_->p_device_scoring_->Synchronize();
  } catch (...) {
    rollback_error = std::current_exception();
  }
  if (step.reservation) {
    try {
      step.reservation->Release();
    } catch (...) {
      if (!rollback_error) {
        rollback_error = std::current_exception();
      }
    }
    step.reservation.reset();
  }
  for (size_t i = 0; i < step.plan.requests.size(); ++i) {
    if (step.newly_created[i]) {
      mtp_requests_.erase(step.target_requests[i].get());
      continue;
    }
    try {
      step.plan.requests[i].request->RestoreStateForTransaction();
    } catch (...) {
      if (!rollback_error) {
        rollback_error = std::current_exception();
      }
    }
  }
  if (rollback_error) {
    std::rethrow_exception(rollback_error);
  }
}

void Engine::CommitMtpStep(MtpStep& step) {
  for (size_t i = 0; i < step.plan.requests.size(); ++i) {
    if (!step.newly_created[i]) {
      step.plan.requests[i].request->CommitStateForTransaction();
    }
  }
  step.reservation->Commit();
  step.reservation.reset();
  for (size_t i = 0; i < step.plan.requests.size(); ++i) {
    step.plan.requests[i].request->CommitAuxiliaryDecoderStep();
  }
}

void Engine::PublishMtpDrafts(MtpStep& step) {
  for (size_t i = 0; i < step.plan.requests.size(); ++i) {
    step.target_requests[i]->SetDraftTokens(step.drafts[i]);
  }
}

void Engine::RecordSpeculativeCommit(const StepPlan& plan) noexcept {
  for (const auto& entry : plan.requests) {
    if (entry.draft_token_count == 0) {
      continue;
    }

    const size_t accepted = entry.request->AcceptedDraftTokenCount();
    // EvaluatedDraftTokenCount() is tracked directly at the actual verification source (the
    // greedy loop in Request::CommitAcceptedDraftsForTransaction, and the sampled/batched stage
    // loop's AppendAcceptedSampledToken/PromoteFinalStageAsAcceptedDraft/
    // MarkFinalStageAsEvaluatedNonAcceptedDraft in
    // ScheduledRequests::GenerateNextTokensForTransaction),
    // not inferred here from accepted/finish_reason/token_appended after the fact. It counts draft
    // positions logically resolved before the committed terminal boundary; greedy comparisons may
    // have been precomputed for later positions. The old inference overcounted a limit-truncated
    // round -- e.g. 5 proposed, budget for 2, both confirmed: the logical evaluated prefix is 2,
    // not accepted + 1 = 3.
    const size_t evaluated = entry.request->EvaluatedDraftTokenCount();
    ++speculative_stats_.rounds;
    ++speculative_stats_.completed_rounds;
    speculative_stats_.draft_tokens_proposed += entry.draft_token_count;
    speculative_stats_.draft_tokens_evaluated += evaluated;
    speculative_stats_.draft_tokens_accepted += accepted;
    ++speculative_stats_.acceptance_length_histogram[accepted];
    if (accepted == 0) {
      ++speculative_stats_.zero_accept_rounds;
    } else if (accepted == entry.draft_token_count) {
      ++speculative_stats_.full_accept_rounds;
    } else {
      ++speculative_stats_.partial_accept_rounds;
    }
  }
}

void Engine::ValidateOwnerThread() const {
  if (std::this_thread::get_id() != owner_thread_) {
    throw std::runtime_error(
        "Engine operations must be called from the Engine owner thread.");
  }
}

void Engine::ValidateRunAllowed() const {
  ValidateOwnerThread();
  if (delivering_deferred_warnings_) {
    throw std::logic_error("Engine::Run cannot be called from a log callback invoked by Engine::Run.");
  }
}

std::shared_ptr<Request> Engine::CreateRequest(const RequestOptions& options) {
  ValidateOwnerThread();
  CompleteNonresidentClosedRequests();
  ReclaimAbandonedRequests();
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  const auto& model_search = model_->config_->search;
  // These model-fixed checks stay at Request creation because tests and embedders can construct an
  // Engine with injected dependencies, bypassing CreateDependencies() and its model validation.
  if (model_search.max_length <= 0) {
    throw std::runtime_error(
        "The model's search.max_length must be greater than zero; actual value is " +
        std::to_string(model_search.max_length) + ".");
  }
  // The Engine expresses a per-turn floor through TurnOptions::min_generated_tokens. A model that
  // still carries the legacy session-absolute floor would silently mean something else here, so it
  // is rejected rather than reinterpreted -- but the caller can clear it without editing the model
  // directory, through the config overlay that OgaCreateConfig/OgaConfigOverlay already support.
  if (model_search.min_length != 0) {
    throw std::runtime_error(
        "The model configures a nonzero search.min_length (" +
        std::to_string(model_search.min_length) +
        "), which is a session-absolute floor the Engine does not support; its minimum is per "
        "turn. Clear it on the Config before creating the model -- "
        R"(OgaConfigOverlay(config, "{\"search\":{\"min_length\":0}}"), or in Python )"
        R"(config.overlay('{"search": {"min_length": 0}}') -- and use )"
        "OgaTurnOptionsSetMinGeneratedTokens for a per-turn minimum instead.");
  }
  // Beam search does not implement the Engine's deferred completion contract -- its next tokens are
  // never copied back -- and a Request is one sequence, so the Engine forces num_beams to 1 in the
  // private search parameters it derives. Silently forcing a model that asked for beams would
  // decode something the caller never requested, so a model-configured value other than 1 is
  // rejected here instead. The overlay clears it without editing the model directory.
  if (model_search.num_beams != 1) {
    throw std::runtime_error(
        "The model configures search.num_beams = " +
        std::to_string(model_search.num_beams) +
        ", and beam search is not supported by the Engine; every Engine Request decodes one "
        "sequence with one beam. Clear it on the Config before creating the model -- "
        R"(OgaConfigOverlay(config, "{\"search\":{\"num_beams\":1}}"), or in Python )"
        R"(config.overlay('{"search": {"num_beams": 1}}') -- )"
        "and batch across Requests instead.");
  }
  const size_t configured_default = static_cast<size_t>(model_search.max_length);
  const uint64_t capability = GetCapabilities().max_request_length;
  if (capability > std::numeric_limits<size_t>::max()) {
    throw std::overflow_error("Engine max_request_length exceeds size_t.");
  }
  const size_t engine_ceiling = capability == 0 ? configured_default : static_cast<size_t>(capability);
  const size_t max_session_tokens =
      options.max_session_tokens.value_or(std::min(configured_default, engine_ceiling));
  if (max_session_tokens == 0 || max_session_tokens > engine_ceiling) {
    const char* ceiling_name =
        capability == 0 ? "model-configured search.max_length" : "Engine's max_request_length";
    throw std::runtime_error(
        "max_session_tokens (" + std::to_string(max_session_tokens) +
        ") must be greater than zero and no greater than the " + ceiling_name + " (" +
        std::to_string(engine_ceiling) + ").");
  }
  auto request = std::make_shared<Request>(
      *model_, max_session_tokens, abandonment_pending_);
  auto engine = shared_from_this();

  // Fatal handling preserves every token event from the current step, then needs one terminal
  // event per tracked Request plus a request-less fallback. Grow dedicated storage before
  // publishing the Request so terminalization cannot allocate.
  if (fatal_events_.max_size() < kFatalEventOverhead ||
      max_step_event_count_ >
          fatal_events_.max_size() - kFatalEventOverhead ||
      tracked_requests_.size() >
          fatal_events_.max_size() - kFatalEventOverhead -
              max_step_event_count_) {
    throw std::overflow_error(
        "Engine fatal event capacity exceeds the supported size.");
  }
  fatal_events_.reserve(
      max_step_event_count_ + tracked_requests_.size() + kFatalEventOverhead);
  tracked_requests_.push_back(request);
  request->AttachToEngine(std::move(engine));
  return request;
}

uint64_t Engine::BeginTurn(const std::shared_ptr<Request>& request, const std::string& prompt,
                           const TurnOptions& options, const Images* images) {
  ValidateOwnerThread();
  CompleteNonresidentClosedRequests();
  ReclaimAbandonedRequests();
  if (health_ == EngineHealth::Unhealthy) std::rethrow_exception(fatal_error_);
  if (!request || !request->BelongsTo(*this))
    throw std::invalid_argument("Cannot begin a turn for a request that does not belong to this engine.");
  if (prompt.find('\0') != std::string::npos) throw std::invalid_argument("A formatted prompt must not contain embedded NUL.");
  if (!IsValidUtf8(prompt)) throw std::invalid_argument("A formatted prompt must be valid UTF-8.");
  if (!media_store_) {
    if (images && images->num_images_ != 0) throw std::invalid_argument("This Engine model does not support image inputs.");
    const auto tokens = GetOrCreateStopTokenizer()->Encode(prompt.c_str());
    return BeginTurn(request, tokens, options);
  }
  const auto raw = GetOrCreateStopTokenizer()->Encode(prompt.c_str());
  request->ValidateTurnAdmission(raw, options);
  const size_t first_row = static_cast<size_t>(request->CurrentSequenceLength());
  // Match Request::ValidateAppendLength's reserved generated-token row before preprocessing.
  auto prepared = media_store_->Prepare(prompt, raw, images, first_row, request->MaxSessionTokens() - first_row - 1);
  request->ReserveMedia(prepared.media.size());
  media_store_->ReserveItems(prepared.media.size());
  const auto turn_id = AdmitTurn(request, prepared.tokens, options);
  media_store_->Retain(prepared.media);
  request->AppendMedia(prepared.media);
  return turn_id;
}

uint64_t Engine::BeginTurn(const std::shared_ptr<Request>& request,
                           std::span<const int32_t> tokens,
                           const TurnOptions& options) {
  ValidateOwnerThread();
  CompleteNonresidentClosedRequests();
  ReclaimAbandonedRequests();
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  if (!request || !request->BelongsTo(*this)) {
    throw std::runtime_error(
        "Cannot begin a turn for a request that does not belong to this engine.");
  }
  if (media_store_) media_store_->ValidateTextTokens(tokens);
  return AdmitTurn(request, tokens, options);
}

uint64_t Engine::AdmitTurn(const std::shared_ptr<Request>& request, std::span<const int32_t> tokens,
                           const TurnOptions& options) {
  request->ValidateTurnAdmission(tokens, options);
  if (backend_capabilities_.SelectsOwnTokens()) {
    const int vocab_size = model_->config_->model.vocab_size;
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] < 0 || tokens[i] >= vocab_size) {
        throw std::invalid_argument("Prompt token " + std::to_string(i) + " has id " +
                                    std::to_string(tokens[i]) + ", outside [0, " + std::to_string(vocab_size) +
                                    ") (model.vocab_size).");
      }
    }
  }

  // Resolve and validate this turn's complete policy before any Request mutation, so an
  // unsatisfiable combination leaves the previous completed turn entirely reusable.
  const bool dynamic_batching = backend_capabilities_.UsesTransactions();
  const auto policy = ResolveTurnPolicy(model_->config_->search, options);
  const size_t turn_prompt_length =
      static_cast<size_t>(request->IsAwaitingFirstTurn()
                              ? 0
                              : request->CurrentSequenceLength()) +
      tokens.size();
  ValidateTurnPolicy(policy, options, model_->p_device_scoring_->GetType(),
                     model_->config_->model.vocab_size, turn_prompt_length,
                     request->MaxSessionTokens());
  model_executor_->ValidateTurn(policy, options);
  const bool supports_whole_turn_guidance = backend_capabilities_.supports_guidance ||
                                            (backend_capabilities_.supports_greedy_whole_turn_guidance && policy.IsGreedy() &&
                                             !options.delimited_guidance && !options.guidance_fast_forward && options.stop_strings.empty());
  if ((!backend_capabilities_.supports_sampling && !policy.IsGreedy()) ||
      (!backend_capabilities_.supports_penalties &&
       (policy.repetition_penalty != 1.0f || policy.no_repeat_ngram_size != 0)) ||
      (!backend_capabilities_.supports_min_generated_tokens && policy.min_generated_tokens != 0) ||
      (!supports_whole_turn_guidance &&
       (!options.guidance_type.empty() || !options.guidance_data.empty() || options.delimited_guidance ||
        options.guidance_fast_forward))) {
    throw std::runtime_error("The selected execution backend does not support the requested turn policy.");
  }
  // Static batching completes generation through a non-transactional path (RunStatic) that cannot
  // stage, roll back, or replay a stop match, never appends grammar-forced tokens, and creates its
  // sampler RNG state once when the Request joins the batch rather than inside a rollback-capable
  // step. Reject these options before any Request mutation rather than letting a turn run without
  // the guarantee its options promise.
  if (!dynamic_batching) {
    if (options.delimited_guidance) {
      throw std::runtime_error("Delimited guidance requires an Engine configured for dynamic batching.");
    }
    if (options.guidance_fast_forward) {
      throw std::runtime_error(
          "Guidance fast-forward requires an Engine configured for dynamic batching.");
    }
    // An executor that commits its own tokens runs them through Request::CommitExternalTokens, which
    // observes stop strings token by token and only ever ends the turn, so it has nothing to roll back.
    if (!options.stop_strings.empty() && !backend_capabilities_.supports_stop_strings) {
      throw std::runtime_error(
          "Stop strings require an Engine configured for dynamic batching.");
    }
    if (options.seed) {
      throw std::runtime_error(
          "A per-turn seed requires an Engine configured for dynamic batching.");
    }
  }
  if (options.seed && !backend_capabilities_.supports_per_turn_seed) {
    throw std::runtime_error(
        "A per-turn seed requires a batched sampler that supports transaction rollback.");
  }

  if ((!options.stop_strings.empty() && !backend_capabilities_.supports_stop_strings) ||
      (options.delimited_guidance && !backend_capabilities_.supports_delimited_guidance)) {
    throw std::runtime_error("The selected execution backend does not support the requested stop or guidance policy.");
  }

  const bool first_turn = request->IsAwaitingFirstTurn();
  bool allow_nonresident = false;
  if (!first_turn) {
    const bool restartable_canceled_turn =
        request->IsRestartableCanceledTurn() &&
        !cache_manager_->IsResident(request);
    const bool replay_rewound_request =
        request->NeedsReplayAfterRewind() &&
        !cache_manager_->IsResident(request);
    allow_nonresident =
        restartable_canceled_turn || replay_rewound_request;
    ValidateRequestCanContinue(request, allow_nonresident);
    if (!allow_nonresident) {
      request->ValidateContinuousDecodingSupport();
    }
  }

  RequestTurnAdmission admission;
  admission.policy = policy;
  bool added_to_scheduler = false;

  // Build this turn's complete stop controller and guidance processor (or leave either null for a
  // turn that does not use them) before any Request or Engine mutation: tokenizer/stream
  // construction and grammar compilation can throw, and at this point nothing has been touched yet,
  // so a failure here leaves the Request, its MTP shadow, and Engine health entirely unchanged for
  // a caller to retry. Ownership passes into admission; Request::CommitTurnAdmission() installs
  // them, and Request::RollbackTurnAdmission() (or simply this function returning through the catch
  // below) discards them without ever having touched the Request's live state.
  if (!options.stop_strings.empty()) {
    admission.pending_stop_controller = std::make_unique<StopStringController>(
        GetOrCreateStopTokenizer(), options.stop_strings);
  }
  admission.pending_guidance = CreateTurnGuidance(options);

  // A continuation appends a prompt the MTP shadow never sees, so keeping the shadow would leave it
  // a concatenation of generated tokens across turns with the intervening prompt missing. Drop it
  // here so the next drafted step rebuilds a suffix-local shadow, matching fresh-turn semantics.
  // Doing it before admission keeps a rolled back turn consistent: the shadow is simply rebuilt.
  CloseMtpRequest(request);

  try {
    request->PrepareTurnAdmission(tokens, admission);
    if (first_turn || allow_nonresident) {
      scheduler_->AddRequest(request);
      added_to_scheduler = first_turn;
    }
    return request->CommitTurnAdmission(options, admission);
  } catch (...) {
    const auto append_error = std::current_exception();
    try {
      if (added_to_scheduler) {
        scheduler_->RemoveRequest(request);
      }
      request->RollbackTurnAdmission(admission);
    } catch (...) {
      HandleContinuationRestoreFailure(
          request, append_error, std::current_exception());
    }
    std::rethrow_exception(append_error);
  }
}

bool Engine::CancelRequest(const std::shared_ptr<Request>& request, uint64_t turn_id) {
  ValidateOwnerThread();
  if (!request) {
    throw std::runtime_error(
        "Cannot cancel a request that does not belong to this engine.");
  }
  if (!request->CanCancelFromEngine(*this, turn_id)) {
    return false;
  }
  pending_events_.erase(
      pending_events_.begin(),
      pending_events_.begin() + static_cast<ptrdiff_t>(pending_event_index_));
  pending_event_index_ = 0;
  auto existing = std::find_if(
      pending_events_.rbegin(), pending_events_.rend(),
      [&request, turn_id](const EngineEvent& event) {
        return event.request == request && event.turn_id == turn_id;
      });
  const bool has_existing_event = existing != pending_events_.rend();
  if (!has_existing_event) {
    pending_events_.reserve(pending_events_.size() + 1);
  }

  // The canceled turn's suffix is gone, so the shadow that mirrored it must not survive into the
  // next turn. Release it before changing request state so a cleanup failure leaves cancellation
  // retryable.
  CloseMtpRequest(request);
  const auto counters =
      request->CompleteCancelFromEngine(*this, turn_id);
  EngineEvent terminal;
  terminal.request = request;
  terminal.turn_id = turn_id;
  terminal.flags = EngineEventFlagTurnFinished;
  terminal.finish_reason = GenerationFinishReason::Canceled;
  terminal.matched_stop_string_index = -1;
  terminal.usage = {
      counters.prompt_tokens,
      counters.generated_tokens,
      request->TurnCachedPromptTokens()};
  if (has_existing_event) {
    existing->flags |= terminal.flags;
    existing->finish_reason = terminal.finish_reason;
    existing->terminal_token_id = terminal.terminal_token_id;
    // CanCancelFromEngine() only allows this merge while the Request is still executable, and a
    // committed StopString match makes it TurnComplete in the very same step that stages the
    // match's terminal event -- so `existing` here can only ever be a non-terminal (Token-only)
    // event, whose matched index is already -1. Copy the terminal value explicitly so the merge
    // preserves the event invariant without relying on that precondition.
    existing->matched_stop_string_index = terminal.matched_stop_string_index;
    existing->usage = terminal.usage;
  } else {
    pending_events_.push_back(std::move(terminal));
  }
  return true;
}

void Engine::RewindRequestToStartOfTurn(
    const std::shared_ptr<Request>& request,
    uint64_t turn_id) {
  ValidateOwnerThread();
  CompleteNonresidentClosedRequests();
  ReclaimAbandonedRequests();
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  if (!request || !request->BelongsTo(*this)) {
    throw std::runtime_error(
        "Cannot rewind a request that does not belong to this engine.");
  }
  if (!IsTurnComplete(request->Status())) {
    if (IsClosed(request->Status())) {
      throw std::runtime_error("Cannot rewind a closed request.");
    }
    throw std::runtime_error(
        "Request rewind is only valid after the current turn is complete.");
  }
  if (request->FinishReason() == GenerationFinishReason::Failed) {
    throw std::runtime_error(
        "Cannot rewind a Request whose current turn failed.");
  }
  if (std::find_if(
          pending_events_.begin() +
              static_cast<ptrdiff_t>(pending_event_index_),
          pending_events_.end(),
          [&request](const EngineEvent& event) {
            return event.request == request;
          }) != pending_events_.end()) {
    throw std::runtime_error(
        "Cannot rewind a request while an Engine event is pending; "
        "call Engine::Run() to drain the event before rewinding.");
  }

  if (backend_capabilities_.rewind == BackendRewind::Unsupported) {
    throw std::runtime_error("The selected execution backend does not support request rewind.");
  }
  const bool resident = cache_manager_->IsResident(request);
  if (!resident && !request->IsRestartableCanceledTurn() &&
      !request->NeedsReplayAfterRewind()) {
    throw std::runtime_error(
        "Cannot rewind a request whose model state is no longer resident.");
  }

  // Every fallible preparation and temporary allocation completes before committed target-cache
  // ownership changes. The cache managers validate their complete release up front, then publish
  // the ownership change through allocation-free no-throw operations.
  cache_manager_->ValidateRewind(request);
  auto rewind_state =
      request->PrepareRewindToStartOfTurn(turn_id);
  // Auxiliary decoders mirror a generated suffix that is no longer authoritative after rewind.
  // Release them before the target cache so any fallible cleanup leaves target ownership intact.
  CloseMtpRequest(request);
  if (dflash2_drafter_) {
    dflash2_drafter_->Release(request.get());
  }
  cache_manager_->ReleaseForRewind(request);
  request->CommitRewind(std::move(rewind_state));
}

void Engine::CloseRequest(const std::shared_ptr<Request>& request) {
  ValidateOwnerThread();
  if (request && IsClosed(request->status_)) {
    return;
  }
  if (!request || !request->BelongsTo(*this)) {
    throw std::runtime_error("Cannot close a request that does not belong to this engine.");
  }
  scheduler_->RemoveRequest(request);
  const bool retain_static_runtime_state =
      !backend_capabilities_.UsesTransactions() &&
      cache_manager_->IsResident(request);

  CloseMtpRequest(request);
  if (dflash2_drafter_) {
    dflash2_drafter_->Release(request.get());
  }

  pending_events_.erase(
      pending_events_.begin(),
      pending_events_.begin() + static_cast<ptrdiff_t>(pending_event_index_));
  pending_event_index_ = 0;
  pending_events_.erase(
      std::remove_if(
          pending_events_.begin(), pending_events_.end(),
          [&request](const EngineEvent& event) { return event.request == request; }),
      pending_events_.end());
  staged_events_.erase(
      std::remove_if(
          staged_events_.begin(), staged_events_.end(),
          [&request](const EngineEvent& event) { return event.request == request; }),
      staged_events_.end());
  // Abandonment retries rely on every potentially throwing removal step remaining before this
  // logical-close transition. Everything below it must remain allocation-free and non-throwing.
  request->MarkClosedFromEngine(*this);
  if (retain_static_runtime_state) {
    return;
  }

  request->CompleteCloseFromEngine(*this);
  tracked_requests_.erase(
      std::remove_if(
          tracked_requests_.begin(), tracked_requests_.end(),
          [&request](const std::shared_ptr<Request>& tracked) {
            return tracked == request;
          }),
      tracked_requests_.end());
}

void Engine::CloseMtpRequest(const std::shared_ptr<Request>& request) {
  const auto mtp_it = mtp_requests_.find(request.get());
  if (mtp_it == mtp_requests_.end()) {
    return;
  }
  std::vector<std::shared_ptr<Request>> mtp_requests{mtp_it->second};
  mtp_cache_manager_->Deallocate(mtp_requests);
  mtp_it->second->CompleteCloseFromEngine(*this);
  mtp_requests_.erase(mtp_it);
}

void Engine::DetachRequestForTeardown(
    const std::shared_ptr<Request>& request) noexcept {
  if (!request) {
    return;
  }

  scheduler_->DetachRequestForTeardown(request);
  if (dflash2_drafter_) {
    try {
      dflash2_drafter_->Release(request.get());
    } catch (...) {
    }
  }
  if (const auto mtp_it = mtp_requests_.find(request.get());
      mtp_it != mtp_requests_.end()) {
    try {
      std::vector<std::shared_ptr<Request>> mtp_requests{mtp_it->second};
      mtp_cache_manager_->Deallocate(mtp_requests);
    } catch (...) {
    }
    mtp_it->second->CompleteCloseFromEngine(*this);
    mtp_requests_.erase(mtp_it);
  }
  pending_events_.erase(
      pending_events_.begin(),
      pending_events_.begin() + static_cast<ptrdiff_t>(pending_event_index_));
  pending_event_index_ = 0;
  pending_events_.erase(
      std::remove_if(
          pending_events_.begin(), pending_events_.end(),
          [&request](const EngineEvent& event) {
            return event.request == request;
          }),
      pending_events_.end());
  staged_events_.erase(
      std::remove_if(
          staged_events_.begin(), staged_events_.end(),
          [&request](const EngineEvent& event) {
            return event.request == request;
          }),
      staged_events_.end());
  request->CompleteCloseFromEngine(*this);
}

void Engine::ReclaimAbandonedRequests() {
  // ExternalRelease only publishes an atomic abandonment marker. The host's owner-thread boundary
  // can safely perform the normal removal sequence: logical scheduler removal, ready-notification
  // purge, and terminal close. Dynamic cache ownership is released immediately; a resident static
  // batch row can remain physically retained until the batch is recycled.
  if (!abandonment_pending_->exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  try {
    while (true) {
      const auto abandoned = std::find_if(
          tracked_requests_.begin(), tracked_requests_.end(),
          [this](const std::shared_ptr<Request>& request) {
            return request &&
                   !IsClosed(request->status_) &&
                   request->BelongsTo(*this) &&
                   request->ExternalReferencesAbandoned();
          });
      if (abandoned == tracked_requests_.end()) {
        return;
      }

      auto request = *abandoned;
      // Recheck immediately before removal in case an external owner was reacquired before this
      // serialized boundary.
      if (request->ExternalReferencesAbandoned()) {
        CloseRequest(request);
      }
    }
  } catch (const std::bad_alloc&) {
    abandonment_pending_->store(true, std::memory_order_release);
    throw;
  } catch (...) {
    MarkUnhealthyAndThrow(
        StepOutcomeKind::ExecutionContractFailure,
        /*transaction_id=*/0,
        nullptr,
        "Abandoned Request cleanup violated Engine ownership invariants.",
        std::current_exception());
  }
}

void Engine::CompleteNonresidentClosedRequests() {
  tracked_requests_.erase(
      std::remove_if(
          tracked_requests_.begin(), tracked_requests_.end(),
          [this](const std::shared_ptr<Request>& request) {
            if (!request || !IsClosed(request->status_) ||
                !request->BelongsTo(*this) ||
                cache_manager_->IsResident(request)) {
              return false;
            }
            request->CompleteCloseFromEngine(*this);
            return true;
          }),
      tracked_requests_.end());
}

void Engine::ValidateRequestCanContinue(
    const std::shared_ptr<Request>& request,
    bool allow_nonresident) const {
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  if (!request->BelongsTo(*this)) {
    throw std::runtime_error("Cannot continue a request that does not belong to this engine.");
  }
  if (request->FinishReason() == GenerationFinishReason::Failed) {
    throw std::runtime_error("Cannot continue a Request whose current turn failed.");
  }

  if (!allow_nonresident && !cache_manager_->IsResident(request)) {
    throw std::runtime_error("Cannot continue a request whose model state is no longer resident.");
  }

  if (std::find_if(
          pending_events_.begin() + static_cast<ptrdiff_t>(pending_event_index_),
          pending_events_.end(),
          [&request](const EngineEvent& event) {
            return event.request == request;
          }) != pending_events_.end()) {
    throw std::runtime_error(
        "Cannot continue a request while an Engine event is pending; "
        "call Engine::Run() to drain the event before continuing.");
  }

  if (!allow_nonresident &&
      !backend_capabilities_.SupportsIndependentAdmission() &&
      cache_manager_->ResidentRequestCount() > 1) {
    throw std::runtime_error(
        "Continuous decoding requires exactly one resident request in a "
        "static engine batch; actual resident request count is " +
        std::to_string(cache_manager_->ResidentRequestCount()) + ".");
  }
}

[[noreturn]] void Engine::HandleContinuationRestoreFailure(
    const std::shared_ptr<Request>& request,
    std::exception_ptr append_error,
    std::exception_ptr restore_error) {
  request->MarkFailedFromEngine(*this);
  std::exception_ptr close_error;
  try {
    CloseRequest(request);
  } catch (...) {
    close_error = std::current_exception();
    DetachRequestForTeardown(request);
    tracked_requests_.erase(
        std::remove(tracked_requests_.begin(), tracked_requests_.end(), request),
        tracked_requests_.end());
  }

  std::string message;
  try {
    message = AddExceptionCause(
        "Continuation append failed and its Search state could not be restored.",
        append_error);
    if (close_error) {
      message = AddExceptionCause(
          std::move(message) + " Closing the poisoned request also failed.",
          close_error);
    }
  } catch (...) {
    MarkUnhealthyAndThrow(
        StepOutcomeKind::FatalExecutionFailure,
        /*transaction_id=*/0,
        request.get(),
        "Continuation append or restore failed, and constructing its diagnostic also failed.",
        std::current_exception());
  }
  MarkUnhealthyAndThrow(
      StepOutcomeKind::FatalExecutionFailure,
      /*transaction_id=*/0,
      request.get(),
      message,
      restore_error);
}

size_t Engine::Run(std::span<EngineEvent> events, size_t* published_count) {
  ValidateRunAllowed();
  // Every successful return publishes its count, before deferred warnings reach log callbacks.
  const auto publish = [published_count](size_t count) {
    if (published_count) {
      *published_count = count;
    }
    return count;
  };
  if (events.empty()) {
    if (health_ == EngineHealth::Unhealthy) {
      std::rethrow_exception(fatal_error_);
    }
    return publish(0);
  }
  // Deferred warnings wait until the queue is empty: a callback that exits the thread would strand
  // queued events that only this Engine's owner thread can drain.
  const auto drain = [&] {
    const size_t count = publish(DrainPendingEvents(events));
    DeliverDeferredWarnings();
    return count;
  };
  CompleteNonresidentClosedRequests();
  bool drain_backlog = false;
  try {
    ReclaimAbandonedRequests();
  } catch (const EngineStepError&) {
    if (pending_event_index_ == pending_events_.size()) {
      throw;
    }
    // Drain outside the handler so a warning callback never runs inside it.
    drain_backlog = true;
  }
  if (drain_backlog || pending_event_index_ < pending_events_.size()) {
    return drain();
  }
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  try {
    if (backend_capabilities_.UsesTransactions()) {
      RunDynamic();
    } else {
      RunStatic();
    }
  } catch (const EngineStepError& error) {
    if (pending_events_.empty()) {
      RetainEvent(EventFromStepError(
          error, std::current_exception()));
    }
  }
  return drain();
}

void Engine::DeliverDeferredWarnings() {
  if (dflash2_drafter_ && dflash2_drafter_->TakeUnreadableGammaObservation()) {
    dflash2_gamma_warning_pending_ = true;
  }
  if (!dflash2_gamma_warning_pending_ || pending_event_index_ < pending_events_.size() ||
      !g_log.enabled || !g_log.warning) {
    return;
  }
  dflash2_gamma_warning_pending_ = false;
  // The step has committed and its events are published to the caller, so a callback that exits
  // the thread loses nothing. A nested Run could reuse that buffer or drain later events, so reject it.
  struct Delivering {
    bool& active;
    explicit Delivering(bool& flag) : active{flag} { active = true; }
    ~Delivering() { active = false; }
  } delivering{delivering_deferred_warnings_};
  Dflash2Drafter::LogUnreadableGammaWarning();
}

void Engine::RunStatic() {
  if (scheduler_->HasPendingRequests()) {
    auto scheduling = [&]() -> NontransactionalSchedulingResult {
      try {
        return scheduler_->ScheduleStep();
      } catch (...) {
        MarkUnhealthyAndThrow(
            StepOutcomeKind::ExecutionContractFailure,
            /*transaction_id=*/0,
            nullptr,
            "Static scheduler failed and the Engine is no longer healthy.",
            std::current_exception());
      }
    }();
    if (!scheduling.scheduled) {
      if (scheduling.outcome.kind == StepOutcomeKind::UnserviceableRequest) {
        RetainEvent(FailUnserviceableRequest(scheduling.outcome.request_id));
      } else if (scheduling.outcome.kind == StepOutcomeKind::CapacityDeferred) {
        ++transaction_metrics_.capacity_deferrals;
      } else if (scheduling.outcome.kind != StepOutcomeKind::NoWork) {
        MarkUnhealthyAndThrow(StepOutcomeKind::ExecutionContractFailure, 0, nullptr,
                              "Static scheduler returned an invalid non-executable outcome.", nullptr);
      }
      return;
    }
    auto& scheduled_requests = *scheduling.scheduled;
    if (scheduling.outcome.kind != StepOutcomeKind::Committed || !scheduled_requests) {
      MarkUnhealthyAndThrow(StepOutcomeKind::ExecutionContractFailure, 0, nullptr,
                            "Static scheduler returned contradictory executable work.", nullptr);
    }
    // Scheduling may recycle an all-terminal static batch. Closed rows retain their Search,
    // parameters, host tokens, and length metadata only until that shared allocation is gone;
    // finish their physical close before executing the replacement batch.
    CompleteNonresidentClosedRequests();

    try {
      scheduled_requests.SetBackendLimits(backend_capabilities_.max_slots, backend_capabilities_.max_result_tokens);
      model_executor_->Decode(scheduled_requests);
      if (backend_capabilities_.SelectsOwnTokens() !=
          (scheduled_requests.OutputKind() == StepOutputKind::BackendRows))
        throw std::logic_error("Executor output protocol contradicts the resolved backend capabilities.");
      if (!model_executor_->SelectsOwnTokens()) {
        ++speculative_stats_.target_forward_passes;
      }
      scheduled_requests.GenerateNextTokens(step_results_);
      model_executor_->OnStepCommitted(scheduled_requests, step_results_);
      for (size_t i = 0; i < scheduled_requests.size(); ++i) {
        if (step_results_[i].finish_reason == GenerationFinishReason::Failed) {
          auto request = scheduled_requests[i];
          scheduler_->RemoveRequest(request);
          request->CompleteFailedTurnFromEngine(*this);
        }
      }
    } catch (...) {
      MarkUnhealthyAndThrow(
          StepOutcomeKind::FatalExecutionFailure,
          /*transaction_id=*/0,
          nullptr,
          "Static-batch execution failed and the Engine is no longer healthy.",
          std::current_exception());
    }

    staged_events_.clear();
    for (size_t i = 0; i < scheduled_requests.size(); ++i) {
      if (!IsClosed(scheduled_requests[i]->status_) &&
          (step_results_[i].visible_token_count != 0 ||
           step_results_[i].done)) {
        AppendEventsFromStep(scheduled_requests[i], step_results_[i]);
      }
    }
    pending_events_.swap(staged_events_);
    pending_event_index_ = 0;
  }
}

void Engine::RunDynamic() {
  if (scheduler_->HasPendingRequests()) {
    // A dynamic step is a transaction with six phases:
    // plan -> reserve state -> checkpoint request state -> execute -> stage sampled tokens -> commit.
    // Nothing becomes externally visible until the final commit succeeds.
    step_plan_.transaction_id = next_transaction_id_++;
    if (deferred_tree_request_ && (tracked_requests_.size() != 1 || tracked_requests_[0] != deferred_tree_request_)) {
      ResolveDraftTree(/*staged=*/false);
    }
    StepPlanningResult planning_result;
    try {
      // Planning must report ordinary non-executable outcomes through its result. A composite
      // cache consistency failure proves that paged and fixed committed ownership disagree and is
      // fatal. Incidental failures such as allocation errors have not mutated Engine state and may
      // propagate without poisoning the Engine.
      planning_result = scheduler_->PlanStep(step_plan_);
    } catch (const StepPlanningConsistencyError&) {
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          nullptr,
          "Dynamic scheduler planning failed and the Engine is no longer healthy.",
          std::current_exception());
    }
    PrefixAdoptionGuard prefix_adoption_guard{step_plan_};
    if (planning_result.capacity_deferred) {
      ++transaction_metrics_.capacity_deferrals;
    }
    if (planning_result.unserviceable_request_id) {
      RetainEvent(FailUnserviceableRequest(
          planning_result.unserviceable_request_id));
      return;
    }
    if (!planning_result.executable) {
      const auto outcome = planning_result.outcome;
      if (outcome.kind == StepOutcomeKind::PreparationProgress) {
        try {
          if (!media_store_ || !planning_result.preparation_item || !planning_result.preparation_request)
            throw std::logic_error("The media preparation plan has no owning resources.");
          media_store_->Encode(planning_result.preparation_item);
          planning_result.preparation_request->ClearMediaPreparationFailure();
        } catch (const Ort::Exception& error) {
          if (ClassifyOrtExecutionFailure(error.what()) == ExecutionFailureKind::CapacityExceeded) {
            try {
              media_store_->ReleaseFeatures();
            } catch (...) {
              MarkUnhealthyAndThrow(StepOutcomeKind::FatalExecutionFailure, step_plan_.transaction_id,
                                    outcome.request_id, "Failed to release encoder resources.", std::current_exception());
            }
            if (!planning_result.preparation_request->RetryMediaPreparation(planning_result.preparation_item))
              RetainEvent(FailUnserviceableRequest(outcome.request_id));
            return;
          }
          // Synchronization does not prove an unknown kernel failure is item-local; preserve fail-stop semantics.
          MarkUnhealthyAndThrow(StepOutcomeKind::FatalExecutionFailure, step_plan_.transaction_id,
                                outcome.request_id, "Unclassified encoder execution failure.", std::current_exception());
        } catch (...) {
          MarkUnhealthyAndThrow(StepOutcomeKind::FatalExecutionFailure, step_plan_.transaction_id,
                                outcome.request_id, "Encoder preparation violated its execution contract.", std::current_exception());
        }
        return;
      }
      if (outcome.kind == StepOutcomeKind::NoWork &&
          !scheduler_->HasPendingRequests()) {
        return;
      }
      if (outcome.kind == StepOutcomeKind::UnserviceableRequest) {
        RetainEvent(FailUnserviceableRequest(outcome.request_id));
        return;
      }
      if (outcome.kind == StepOutcomeKind::CapacityDeferred) {
        throw EngineStepError{
            outcome,
            "Paged cache capacity deferred all pending requests.",
        };
      }
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          outcome.request_id,
          "Dynamic scheduler returned no executable work while requests remain pending.",
          nullptr);
    }

    std::unique_ptr<CacheStepReservation> reservation;
    try {
      // Reserve every paged block, fixed slot, and fixed staging tensor the complete plan needs up
      // front. The reservation can build model inputs, but it does not alter committed ownership or
      // token boundaries until Commit(). Prove the reservation matches the plan exactly -- required
      // flag, row count, new-slot count, staging bytes, and per-row request identity -- so a plan/reservation
      // divergence fails here (fatal) rather than silently committing mismatched state.
      reservation = cache_manager_->ReserveStep(step_plan_);
      const auto fixed_slots = reservation->FixedStateSlots();
      const bool has_fixed_state = !fixed_slots.empty();
      if (step_plan_.fixed_state.required != has_fixed_state ||
          (has_fixed_state &&
           step_plan_.fixed_state.row_count != step_plan_.requests.size()) ||
          fixed_slots.size() != step_plan_.fixed_state.row_count ||
          reservation->FixedStateNewSlotCount() !=
              step_plan_.fixed_state.new_slot_count ||
          reservation->FixedStateStagingBytes() !=
              step_plan_.fixed_state.staging_bytes) {
        throw std::logic_error(
            "State reservation does not match the planned fixed-state resources.");
      }
      // For a fixed-state plan, every prior condition passing proves
      // fixed_slots.size() == row_count == requests.size(), so indexing requests by a fixed-slot row
      // below is in bounds even when a buggy cache manager over-reports row_count.
      for (size_t row = 0; row < fixed_slots.size(); ++row) {
        if (fixed_slots[row].request_id !=
            step_plan_.requests[row].request_id) {
          throw std::logic_error(
              "Fixed state slots do not match scheduled request row order.");
        }
      }
    } catch (const PrefixSnapshotReadError&) {
      // ReserveStep unwound its provisional ownership and discarded the unreadable checkpoint.
      // The adoption guard restores request boundaries; the next Run replans without that hit.
      ++transaction_metrics_.rollbacks;
      return;
    } catch (...) {
      ++transaction_metrics_.reservation_failures;
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          nullptr,
          "Failed to reserve the planned cache transaction.",
          std::current_exception());
    }

    auto scheduled_requests = [&]() -> ScheduledRequests {
      try {
        return scheduler_->CreateScheduledRequests(step_plan_);
      } catch (...) {
        const auto construction_error = std::current_exception();
        try {
          reservation->Release();
        } catch (...) {
          ++transaction_metrics_.rollbacks;
          MarkUnhealthyAndThrow(
              StepOutcomeKind::FatalExecutionFailure,
              step_plan_.transaction_id,
              nullptr,
              "Failed to release cache state after scheduled-request construction failed.",
              std::current_exception());
        }
        ++transaction_metrics_.rollbacks;
        MarkUnhealthyAndThrow(
            StepOutcomeKind::ExecutionContractFailure,
            step_plan_.transaction_id,
            nullptr,
            "Failed to construct the scheduled request transaction.",
            construction_error);
      }
    }();
    ExecutionContext context{&step_plan_};
    DeferredDraftTree deferred_tree;
    if (deferred_tree_request_) {
      const auto& entry = step_plan_.requests[0];
      if (step_plan_.requests.size() == 1 && entry.request == deferred_tree_request_ && !entry.is_prefill &&
          entry.draft_token_count == deferred_tree_size_) {
        deferred_tree = {host_exchange_.get(), exchange_ticket_, kExchangeInputIds, kExchangeParentIds,
                         [this] { ResolveDraftTree(/*staged=*/true); }};
        context.deferred_tree = &deferred_tree;
      } else {
        // Nothing is staged yet: the plan takes the first nodes of the tree, as many as it has room for.
        ResolveDraftTree(/*staged=*/false);
      }
    }
    context.cache_reservation = reservation->PagedReservation();
    context.fixed_state_slots = reservation->FixedStateSlots();
    context.fixed_state_bindings = reservation->FixedStateBindings();
    context.fixed_state_staging_bytes = reservation->FixedStateStagingBytes();
    if (auto* fixed_reservation = reservation->FixedReservation()) {
      context.fixed_state_binding_key = fixed_reservation->BindingLayoutKey();
    }

    bool request_transaction_active = false;
    std::unique_ptr<MtpStep> mtp_step;
    const auto rollback_transaction = [&]() {
      // Request/search state and composite cache state are checkpointed separately. Both must be
      // restored so a retry observes exactly the state that existed before this Run() call. The
      // reservation's Release() discards fixed provisional slots and staged banks as well as the
      // reserved paged blocks.
      std::exception_ptr rollback_error;
      if (mtp_step) {
        try {
          RollbackMtpStep(*mtp_step);
        } catch (...) {
          rollback_error = std::current_exception();
        }
        mtp_step.reset();
      }
      if (request_transaction_active) {
        try {
          scheduled_requests.RestoreStateForTransaction();
        } catch (...) {
          rollback_error = std::current_exception();
        }
        request_transaction_active = false;
      }
      try {
        reservation->Release();
      } catch (...) {
        if (!rollback_error)
          rollback_error = std::current_exception();
      }
      ++transaction_metrics_.rollbacks;
      if (rollback_error) {
        MarkUnhealthyAndThrow(
            StepOutcomeKind::FatalExecutionFailure,
            step_plan_.transaction_id,
            nullptr,
            "Transaction rollback failed and the Engine is no longer healthy.",
            rollback_error);
      }
    };

    const bool is_dspark = model_->config_->model.dflash2.is_dspark;
    size_t adaptive_verify_context = 0;
    if (dflash2_drafter_ && !dflash2_disabled_ && !is_dspark && step_plan_.requests.size() == 1) {
      const auto& entry = step_plan_.requests.front();
      if (!entry.is_prefill && entry.draft_token_count > 0 &&
          entry.unprocessed_token_count == 1 + entry.draft_token_count) {
        const auto proposal = dflash2_drafter_->LastAdaptiveProposal(entry.request.get());
        // Match the previous choice, not the length after this step accepts drafts.
        // The processed cursor excludes both the anchor and speculative rows.
        if (proposal.draft_width == entry.draft_token_count &&
            proposal.context_length == 1 + static_cast<size_t>(entry.request->ProcessedSequenceLength())) {
          adaptive_verify_context = proposal.context_length;
        }
      }
    }
    const auto step_wall_t0 = std::chrono::steady_clock::now();
    try {
      // Sampling mutates each request's Search state. Checkpoint it before the model run so failures
      // in execution or post-processing can discard the whole batch rather than partially advancing
      // whichever requests happened to finish first.
      scheduled_requests.BeginTransaction();
      request_transaction_active = true;
      model_executor_->Decode(scheduled_requests, context);
      ++speculative_stats_.target_forward_passes;
    } catch (const ModelExecutionError& error) {
      const auto execution_error = std::current_exception();
      rollback_transaction();
      if (error.FailureKind() == ExecutionFailureKind::RetryableAbort ||
          error.FailureKind() == ExecutionFailureKind::CapacityExceeded) {
        ++transaction_metrics_.retryable_aborts;
        throw EngineStepError{
            {error.FailureKind() == ExecutionFailureKind::CapacityExceeded
                 ? StepOutcomeKind::ExecutionCapacityExceeded
                 : StepOutcomeKind::RetryableBatchAbort,
             step_plan_.transaction_id,
             nullptr},
            error.what(),
        };
      }
      MarkUnhealthyAndThrow(
          StepOutcomeKind::FatalExecutionFailure,
          step_plan_.transaction_id,
          nullptr,
          error.what(),
          execution_error);
    } catch (const StepCapacityDeferredError& error) {
      // The cache already confirmed its provisional device mappings were rolled back, so the step
      // can be retried once memory frees up; resident requests keep their committed state.
      rollback_transaction();
      ++transaction_metrics_.capacity_deferrals;
      throw EngineStepError{
          {StepOutcomeKind::CapacityDeferred, step_plan_.transaction_id, nullptr},
          error.what(),
      };
    } catch (...) {
      const auto execution_error = std::current_exception();
      rollback_transaction();
      MarkUnhealthyAndThrow(
          StepOutcomeKind::FatalExecutionFailure,
          step_plan_.transaction_id,
          nullptr,
          "Model execution failed and the Engine is no longer healthy.",
          execution_error);
    }

    staged_event_order_.clear();
    try {
      // Turn the final logits row for each packed request into a staged next-token result. Request
      // counters, host token mirrors, and completion status still remain unchanged in this phase.
      scheduled_requests.GenerateNextTokensForTransaction(
          step_plan_, step_results_);
      if (deferred_tree.gated && host_exchange_->GateTimedOut(deferred_tree.ticket)) {
        // The host was held up and the step ran without its tokens. The request keeps its tree for the next Run().
        rollback_transaction();
        return;
      }
      // A verify step planned cache slots for every draft. Narrow the reservation to the accepted
      // prefix before anything is staged, so the paged and fixed states commit at one boundary.
      for (size_t i = 0; i < step_plan_.requests.size(); ++i) {
        const auto& entry = step_plan_.requests[i];
        if (entry.draft_token_count == 0) {
          continue;
        }
        if (entry.request->WasTreeVerified()) {
          reservation->CommitTreePath(
              i, entry.request_id,
              static_cast<size_t>(entry.request->ProcessedSequenceLength()),
              entry.unprocessed_token_count,
              entry.request->AcceptedTreeNodes(),
              scheduled_requests.AuxHiddenStates(),
              entry.packed_token_offset);
        } else {
          reservation->CommitPrefix(
              i, entry.request_id, entry.unprocessed_token_count,
              entry.unprocessed_token_count - entry.draft_token_count +
                  entry.request->AcceptedDraftTokenCount());
        }
      }
      // MTP drafting is optional acceleration inside a mandatory target transaction. A recoverable
      // head failure (cache pressure, shape mismatch, binding or session error) must not roll the
      // committed target pass back, or a persistent failure would repeat forever with no progress.
      // PrepareMtpStep restores every piece of MTP state before it rethrows, so the target step can
      // commit without drafts. Contract violations and failed MTP rollback stay fatal below.
      try {
        mtp_step = PrepareMtpStep(step_plan_, step_results_, scheduled_requests);
        mtp_consecutive_failures_ = 0;
      } catch (const MtpRollbackError&) {
        throw;
      } catch (const std::logic_error&) {
        throw;
      } catch (...) {
        const auto mtp_error = std::current_exception();
        mtp_step.reset();
        ++speculative_stats_.standard_fallback_steps;
        ++speculative_stats_.mtp_failures;
        ++mtp_consecutive_failures_;
        const bool disable_mtp =
            mtp_consecutive_failures_ >= kMtpFailureDisableThreshold;
        mtp_disabled_ = disable_mtp;
        if ((mtp_consecutive_failures_ == 1 || disable_mtp) &&
            // Log() asserts that logging is enabled, and an assertion abort is not catchable, so
            // the guard has to come before the call rather than inside the try below.
            g_log.enabled && g_log.warning) {
          try {
            Log("warning", AddExceptionCause(
                               disable_mtp
                                   ? "Disabling MTP after repeated proposal failures."
                                   : "MTP proposal failed; using target-only decoding for this step.",
                               mtp_error));
          } catch (...) {
            // Diagnostics must not turn an optional drafter failure into a target failure.
          }
        }
      }
      for (size_t i = 0; i < step_plan_.requests.size(); ++i) {
        if (step_results_[i].visible_token_count != 0 ||
            step_results_[i].done) {
          staged_event_order_.push_back(i);
        }
      }
      std::sort(
          staged_event_order_.begin(), staged_event_order_.end(),
          [this](size_t left, size_t right) {
            return step_plan_.requests[left].scheduling_order <
                   step_plan_.requests[right].scheduling_order;
          });
    } catch (const MtpRollbackError&) {
      const auto rollback_error = std::current_exception();
      rollback_transaction();
      ++transaction_metrics_.post_processing_aborts;
      MarkUnhealthyAndThrow(
          StepOutcomeKind::FatalExecutionFailure,
          step_plan_.transaction_id,
          nullptr,
          "MTP rollback failed and the Engine is no longer healthy.",
          rollback_error);
    } catch (const std::logic_error&) {
      const auto post_processing_error = std::current_exception();
      rollback_transaction();
      ++transaction_metrics_.post_processing_aborts;
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          nullptr,
          "Request post-processing violated the transaction contract.",
          post_processing_error);
    } catch (...) {
      const auto post_processing_error = std::current_exception();
      rollback_transaction();
      ++transaction_metrics_.post_processing_aborts;
      ++transaction_metrics_.retryable_aborts;
      throw EngineStepError{
          {StepOutcomeKind::RetryableBatchAbort,
           step_plan_.transaction_id,
           nullptr},
          AddExceptionCause(
              "Request post-processing failed; the batch was rolled back.",
              post_processing_error),
      };
    }

    // Validate every ownership and capacity precondition and perform all fallible fixed device
    // work into inactive banks without publishing anything.
    try {
      reservation->PrepareCommit();
      if (mtp_step) {
        mtp_step->reservation->PrepareCommit();
      }
    } catch (...) {
      const auto preparation_error = std::current_exception();
      rollback_transaction();
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          nullptr,
          "Transaction preparation failed and the Engine is no longer healthy.",
          preparation_error);
    }

    bool dflash2_feeds_ready = false;
    if (dflash2_drafter_ && !dflash2_disabled_ && MaxDraftTokensPerStep() > 0) {
      // Reads accepted-draft counts that CommitStep clears below. Keep this fallible work on the
      // rollback side of the target transaction's commit boundary. DFlash 2 is optional, so only a
      // contract violation is fatal here; anything else falls back to a target-only commit.
      std::exception_ptr fatal_preparation_error;
      try {
        PrepareDflash2Feeds(step_plan_, step_results_);
        dflash2_feeds_ready = true;
      } catch (const std::logic_error&) {
        fatal_preparation_error = std::current_exception();
      } catch (...) {
        try {
          RecordDflash2Failure(std::current_exception(), false);
        } catch (...) {
          fatal_preparation_error = std::current_exception();
        }
      }
      if (fatal_preparation_error) {
        rollback_transaction();
        MarkUnhealthyAndThrow(
            StepOutcomeKind::ExecutionContractFailure,
            step_plan_.transaction_id,
            nullptr,
            "Transaction preparation failed and the Engine is no longer healthy.",
            fatal_preparation_error);
      }
    }

    try {
      // Everything below crosses the commit boundary and is never retried. Make staged search state
      // durable, publish paged occupancy and the fixed bank flip, then advance the lightweight
      // Request bookkeeping that readers observe. Any failure after this point is fatal because a
      // cooperating component may already have crossed the shared token boundary.
      scheduled_requests.CommitStateForTransaction();
      request_transaction_active = false;
      reservation->Commit();
      prefix_adoption_guard.Commit();
      if (mtp_step) {
        CommitMtpStep(*mtp_step);
      }
      RecordSpeculativeCommit(step_plan_);
      for (size_t i = 0; i < step_plan_.requests.size(); ++i) {
        step_plan_.requests[i].request->CommitStep(
            step_plan_.requests[i], step_results_[i]);
      }
      for (auto& entry : step_plan_.requests) {
        entry.prefix_match.reset();
      }
      try {
        cache_manager_->SealCommittedBlocks(step_plan_);
      } catch (const std::bad_alloc&) {
        cache_manager_->RecordPrefixPublicationRefusal();
      }
      if (mtp_step) {
        PublishMtpDrafts(*mtp_step);
      }
      if (dflash2_feeds_ready) {
        const auto handle_dflash2_error = [&](std::exception_ptr dflash2_error) {
          bool contract_error = false;
          try {
            std::rethrow_exception(dflash2_error);
          } catch (const std::logic_error&) {
            contract_error = true;
          } catch (...) {
          }
          RecordDflash2Failure(dflash2_error, contract_error);
        };
        bool proposal_succeeded = false;
        const auto run_proposal = [&] {
          try {
            RunDflash2Proposal(scheduled_requests);
            proposal_succeeded = true;
          } catch (...) {
            handle_dflash2_error(std::current_exception());
          }
        };
        auto* fixed = reservation->FixedReservation();
        if (fixed &&
            step_plan_.requests.size() == 1 && !step_plan_.requests[0].is_prefill &&
            dflash2_feeds_.size() == 1 && dflash2_feeds_[0].wants_drafts) {
          fixed->ReplayAlongsideDraft(run_proposal);
        } else {
          run_proposal();
        }
        if (proposal_succeeded) {
          try {
            PublishDflash2PrefixCheckpoints();
            dflash2_consecutive_failures_ = 0;
            if (dflash2_feeds_.size() == 1 && dflash2_feeds_[0].adaptive_draft_width) {
              const auto& entry = step_plan_.requests.front();
              const auto step_ms = [&] {
                return std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - step_wall_t0)
                    .count();
              };
              if (is_dspark) {
                if (!entry.is_prefill) {
                  dflash2_drafter_->RecordDsparkVerifyStepLatency(entry.unprocessed_token_count, step_ms());
                }
              } else if (!dflash2_drafts_.front().empty()) {
                const auto proposal = dflash2_drafter_->LastAdaptiveProposal(entry.request.get());
                // Count published choices even when the step is not a steady-state timing sample.
                switch (proposal.draft_width) {
                  case 2:
                    ++speculative_stats_.dflash2_adaptive_width_2;
                    break;
                  case 3:
                    ++speculative_stats_.dflash2_adaptive_width_3;
                    break;
                  case 4:
                    ++speculative_stats_.dflash2_adaptive_width_4;
                    break;
                  case 7:
                    ++speculative_stats_.dflash2_adaptive_width_7;
                    break;
                  case 15:
                    ++speculative_stats_.dflash2_adaptive_width_15;
                    break;
                }
                if (adaptive_verify_context != 0 && proposal.draft_width != 0) {
                  dflash2_drafter_->RecordDflash2VerifyStepLatency(
                      entry.unprocessed_token_count, step_ms(), adaptive_verify_context, proposal.context_length,
                      context.target_graph_warmup || dflash2_drafter_->LastRunWasGraphWarmup());
                }
              }
            }
          } catch (...) {
            handle_dflash2_error(std::current_exception());
          }
        }
      }
    } catch (...) {
      MarkUnhealthyAndThrow(
          StepOutcomeKind::ExecutionContractFailure,
          step_plan_.transaction_id,
          nullptr,
          "Transaction commit failed and the Engine is no longer healthy.",
          std::current_exception());
    }

    // This is speculative preparation for the next step. Its no-throw boundary leaves failed
    // cursors dirty so mask construction retries when the next logits application needs it.
    scheduled_requests.ScheduleGuidanceMasks();

    staged_events_.clear();
    for (size_t i : staged_event_order_) {
      AppendEventsFromStep(
          step_plan_.requests[i].request, step_results_[i]);
    }
    pending_events_.swap(staged_events_);
    pending_event_index_ = 0;
    ++transaction_metrics_.committed_steps;
  }
}

size_t Engine::DrainPendingEvents(std::span<EngineEvent> events) {
  const size_t event_count = std::min(
      events.size(), pending_events_.size() - pending_event_index_);
  std::copy_n(
      pending_events_.begin() + static_cast<ptrdiff_t>(pending_event_index_),
      event_count, events.begin());
  pending_event_index_ += event_count;
  if (pending_event_index_ == pending_events_.size()) {
    pending_events_.clear();
    pending_event_index_ = 0;
  }
  return event_count;
}

void Engine::RetainEvent(EngineEvent event) {
  staged_events_.clear();
  staged_events_.push_back(std::move(event));
  pending_events_.swap(staged_events_);
  pending_event_index_ = 0;
}

void Engine::AppendEventsFromStep(
    const std::shared_ptr<Request>& request,
    const RequestStepResult& result) {
  const auto finish_turn = [&request, &result](EngineEvent& event) {
    event.flags |= EngineEventFlagTurnFinished;
    event.finish_reason = result.finish_reason;
    if (result.finish_reason == GenerationFinishReason::Failed) {
      event.flags |= EngineEventFlagFailed;
      event.error_code = EngineErrorCode::GuidanceDeadEnd;
    }
    if (result.finish_reason == GenerationFinishReason::EosToken) {
      event.terminal_token_id = result.forced_eos_token.value_or(result.token);
    }
    event.matched_stop_string_index = result.matched_stop_string_index;
    event.usage = {
        request->TurnPromptTokens(),
        request->TurnGeneratedTokens(),
        request->TurnCachedPromptTokens()};
  };

  for (size_t i = 0; i < result.visible_token_count; ++i) {
    EngineEvent event;
    event.request = request;
    event.turn_id = request->CurrentTurnId();
    event.flags = EngineEventFlagToken;
    event.token = result.visible_tokens[i];
    if (result.done && i + 1 == result.visible_token_count) {
      finish_turn(event);
    }
    staged_events_.push_back(std::move(event));
  }

  if (result.done && result.visible_token_count == 0) {
    EngineEvent event;
    event.request = request;
    event.turn_id = request->CurrentTurnId();
    finish_turn(event);
    staged_events_.push_back(std::move(event));
  }
}

std::shared_ptr<Request> Engine::FindTrackedRequest(const void* request_id) const {
  for (const auto& tracked : tracked_requests_) {
    if (tracked && tracked.get() == request_id) {
      return tracked;
    }
  }
  return nullptr;
}

EngineEvent Engine::FailUnserviceableRequest(const void* request_id) {
  auto request = FindTrackedRequest(request_id);
  if (!request || !IsExecutable(request->status_)) {
    MarkUnhealthyAndThrow(
        StepOutcomeKind::ExecutionContractFailure,
        step_plan_.transaction_id,
        request_id,
        "The scheduler identified an unknown or non-executable unserviceable Request.",
        nullptr);
  }
  scheduler_->RemoveRequest(request);
  CloseMtpRequest(request);
  if (dflash2_drafter_) {
    dflash2_drafter_->Release(request.get());
  }
  request->CompleteFailedTurnFromEngine(*this);

  EngineEvent event;
  event.request = request;
  event.turn_id = request->CurrentTurnId();
  event.flags = EngineEventFlagTurnFinished | EngineEventFlagFailed;
  event.finish_reason = GenerationFinishReason::Failed;
  event.matched_stop_string_index = -1;
  event.error_code = EngineErrorCode::RequestUnserviceable;
  event.usage = {
      request->TurnPromptTokens(),
      request->TurnGeneratedTokens(),
      request->TurnCachedPromptTokens()};
  return event;
}

EngineEvent Engine::EventFromStepError(
    const EngineStepError& error,
    std::exception_ptr caught_error) noexcept {
  EngineEvent event;
  switch (error.Outcome().kind) {
    case StepOutcomeKind::CapacityDeferred:
      event.flags = EngineEventFlagCapacityBlocked;
      event.error_code = EngineErrorCode::CapacityDeferred;
      break;
    case StepOutcomeKind::ExecutionCapacityExceeded:
      event.flags = EngineEventFlagCapacityBlocked;
      event.error_code = EngineErrorCode::ExecutionCapacityExceeded;
      break;
    case StepOutcomeKind::RetryableBatchAbort:
      event.flags = EngineEventFlagRetryable;
      event.error_code = EngineErrorCode::RetryableExecution;
      break;
    case StepOutcomeKind::ExecutionContractFailure:
      event.flags = EngineEventFlagFailed;
      event.finish_reason = GenerationFinishReason::Failed;
      event.error_code = EngineErrorCode::EngineContractFailure;
      health_ = EngineHealth::Unhealthy;
      if (!fatal_error_) {
        fatal_error_ = caught_error;
      }
      break;
    case StepOutcomeKind::FatalExecutionFailure:
      event.flags = EngineEventFlagFailed;
      event.finish_reason = GenerationFinishReason::Failed;
      event.error_code = EngineErrorCode::EngineExecutionFailure;
      health_ = EngineHealth::Unhealthy;
      if (!fatal_error_) {
        fatal_error_ = caught_error;
      }
      break;
    case StepOutcomeKind::UnserviceableRequest:
    case StepOutcomeKind::NoWork:
    case StepOutcomeKind::PreparationProgress:
    case StepOutcomeKind::Committed:
      // These outcomes must be handled before throwing EngineStepError. Reaching this catch path is
      // itself an Engine contract failure; do not call a helper that can throw while translating it.
      event.flags = EngineEventFlagFailed;
      event.finish_reason = GenerationFinishReason::Failed;
      event.error_code = EngineErrorCode::EngineContractFailure;
      health_ = EngineHealth::Unhealthy;
      if (!fatal_error_) {
        fatal_error_ = fatal_contract_fallback_error_;
      }
      break;
  }
  return event;
}

[[noreturn]] void Engine::MarkUnhealthyAndThrow(
    StepOutcomeKind outcome,
    StepTransactionId transaction_id,
    const void* request_id,
    std::string_view message,
    std::exception_ptr error) {
  if (health_ == EngineHealth::Unhealthy) {
    std::rethrow_exception(fatal_error_);
  }
  model_executor_->OnExecutionFailure();

  std::exception_ptr durable_error =
      outcome == StepOutcomeKind::ExecutionContractFailure
          ? fatal_contract_fallback_error_
          : fatal_execution_fallback_error_;
  try {
    auto candidate_error = make_step_error_(
        {outcome, transaction_id, request_id},
        AddExceptionCause(std::string{message}, error));
    if (IsEngineStepErrorForOutcome(candidate_error, outcome)) {
      durable_error = std::move(candidate_error);
    }
  } catch (...) {
    // The fallback was constructed with the Engine, before any Request could be published.
  }

  fatal_events_.clear();
  for (size_t i = pending_event_index_; i < pending_events_.size(); ++i) {
    const auto& pending = pending_events_[i];
    if (!pending.request ||
        !pending.request->ExternalReferencesAbandoned()) {
      fatal_events_.push_back(pending);
    }
  }
  const auto error_code =
      outcome == StepOutcomeKind::ExecutionContractFailure
          ? EngineErrorCode::EngineContractFailure
          : EngineErrorCode::EngineExecutionFailure;
  bool affected_turn = false;
  for (const auto& request : tracked_requests_) {
    if (request && IsExecutable(request->status_)) {
      request->CompleteFailedTurnFromEngine(*this);
      if (request->ExternalReferencesAbandoned()) {
        continue;
      }
      affected_turn = true;
      EngineEvent event;
      event.request = request;
      event.turn_id = request->CurrentTurnId();
      event.flags = EngineEventFlagTurnFinished | EngineEventFlagFailed;
      event.finish_reason = GenerationFinishReason::Failed;
      event.matched_stop_string_index = -1;
      event.error_code = error_code;
      event.usage = {
          request->TurnPromptTokens(),
          request->TurnGeneratedTokens(),
          request->TurnCachedPromptTokens()};
      const auto existing = std::find_if(
          fatal_events_.rbegin(), fatal_events_.rend(),
          [&request](const EngineEvent& pending) {
            return pending.request == request &&
                   pending.turn_id == request->CurrentTurnId();
          });
      if (existing == fatal_events_.rend()) {
        fatal_events_.push_back(std::move(event));
      } else {
        existing->flags |= event.flags;
        existing->finish_reason = event.finish_reason;
        existing->terminal_token_id = event.terminal_token_id;
        // This merge only runs for a Request this sweep just found IsExecutable(), and a committed
        // StopString match makes a Request TurnComplete in the very same step that stages the
        // match's terminal event -- so `existing` here can only ever be a non-terminal (Token-only)
        // event, whose matched index is already -1 (an already-TurnComplete Request's own pending
        // event, StopString-matched or not, is instead copied through unchanged by the sweep
        // above). Copy the failure value explicitly so the merged event preserves the invariant.
        existing->matched_stop_string_index = event.matched_stop_string_index;
        existing->error_code = event.error_code;
        existing->usage = event.usage;
      }
    }
  }
  if (!affected_turn) {
    EngineEvent event;
    event.flags = EngineEventFlagFailed;
    event.finish_reason = GenerationFinishReason::Failed;
    event.matched_stop_string_index = -1;
    event.error_code = error_code;
    fatal_events_.push_back(std::move(event));
  }

  fatal_error_ = durable_error;
  health_ = EngineHealth::Unhealthy;
  if (outcome == StepOutcomeKind::FatalExecutionFailure ||
      outcome == StepOutcomeKind::ExecutionContractFailure) {
    ++transaction_metrics_.fatal_execution_failures;
  }
  pending_events_.swap(fatal_events_);
  fatal_events_.clear();
  pending_event_index_ = 0;
  std::rethrow_exception(fatal_error_);
}

bool Engine::HasPendingRequests() {
  ValidateOwnerThread();
  CompleteNonresidentClosedRequests();
  try {
    ReclaimAbandonedRequests();
  } catch (const EngineStepError&) {
    if (pending_event_index_ < pending_events_.size()) {
      return true;
    }
    throw;
  }
  return pending_event_index_ < pending_events_.size() ||
         scheduler_->HasPendingRequests();
}

size_t Engine::MaxDraftTokensPerStep() const {
  ValidateOwnerThread();
  return backend_capabilities_.UsesTransactions() &&
                 model_executor_->SupportsDraftVerification()
             ? cache_manager_->MaxDraftTokensPerStep()
             : 0;
}

size_t Engine::MaxDraftTreeTokensPerStep() const {
  ValidateOwnerThread();
  // MTP consumes contiguous target hidden states, not the accepted noncontiguous tree path.
  return !mtp_model_ && backend_capabilities_.UsesTransactions() &&
                 model_executor_->SupportsDraftTreeVerification()
             ? cache_manager_->MaxDraftTreeTokensPerStep()
             : 0;
}

const std::shared_ptr<Tokenizer>& Engine::GetOrCreateStopTokenizer() {
  if (!stop_tokenizer_) {
    stop_tokenizer_ = model_->CreateTokenizer();
  }
  return stop_tokenizer_;
}

std::unique_ptr<ConstrainedLogitsProcessor> Engine::CreateTurnGuidance(
    const TurnOptions& options) const {
  if (options.guidance_fast_forward && options.guidance_type.empty()) {
    throw std::invalid_argument("Guidance fast-forward requires whole-turn guidance.");
  }
  if (options.delimited_guidance) {
    if (!options.guidance_type.empty() || !options.guidance_data.empty()) {
      throw std::invalid_argument("Delimited and whole-turn guidance cannot be combined.");
    }
    const auto& region = *options.delimited_guidance;
    const auto& config = model_->config_->model;
    auto params = std::make_shared<GeneratorParams>(*model_);
    params->search.batch_size = 1;
    params->SetGuidance("lark_grammar", region.grammar, false);
    auto body = CreateGuidanceLogitsProcessor(std::move(params));
    return std::make_unique<DelimitedGuidanceLogitsProcessor>(
        std::move(body), *model_->p_device_, config.vocab_size,
        config.eos_token_id, region.opening_token, region.closing_token);
  }
  if (options.guidance_type.empty() && options.guidance_data.empty()) {
    return nullptr;
  }
  // Guidance is turn-scoped, so its parameters are built here rather than read from the Request:
  // nothing about a previous turn's grammar can leak into this one.
  auto params = std::make_shared<GeneratorParams>(*model_);
  params->search.batch_size = 1;
  params->SetGuidance(options.guidance_type, options.guidance_data, options.guidance_fast_forward);
  if (backend_capabilities_.supports_greedy_whole_turn_guidance && !backend_capabilities_.supports_guidance) {
    return CreateGreedyGuidanceMatcher(*model_, *params);
  }
  return CreateGuidanceLogitsProcessor(std::move(params));
}

SpeculativeStats Engine::GetSpeculativeStats() const {
  // The counters are plain members mutated by Run(), so reading them from a monitoring thread
  // would be a data race.
  ValidateOwnerThread();
  auto stats = speculative_stats_;
  model_executor_->AddSpeculativeStats(stats);
  if (dflash2_drafter_) {
    stats.dflash2_admission_misses = dflash2_drafter_->AdmissionMisses();
  }
  if (stats.draft_tokens_evaluated != 0) {
    stats.acceptance_rate = static_cast<float>(stats.draft_tokens_accepted) /
                            static_cast<float>(stats.draft_tokens_evaluated);
  }
  if (stats.rounds != 0) {
    stats.avg_draft_tokens_per_round =
        static_cast<float>(stats.draft_tokens_proposed) /
        static_cast<float>(stats.rounds);
  }
  return stats;
}

EngineCapabilities Engine::GetCapabilities() const {
  ValidateOwnerThread();
  return {backend_capabilities_.configured_max_batch_size,
          backend_capabilities_.max_scheduled_tokens,
          backend_capabilities_.max_request_length};
}

std::optional<PrefixCacheMetrics> Engine::PrefixCacheStats() const {
  ValidateOwnerThread();
  if (!backend_capabilities_.prefix_reuse) return std::nullopt;
  const auto* metrics = cache_manager_->PrefixMetrics();
  return metrics ? std::optional<PrefixCacheMetrics>{*metrics} : std::nullopt;
}

}  // namespace Generators
