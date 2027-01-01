// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "simple_decoder.h"
#include "hybrid_decoder_io.h"
#include "static_batch_decoder_io.h"
#include "varlen_decoder_io.h"
#include "../../block_drafter.h"
#include "../../models/model_state_manifest.h"
#include "../step_plan.h"

namespace Generators {

SimpleDecoder::SimpleDecoder(std::shared_ptr<DecoderOnly_Model> model,
                             std::shared_ptr<CacheManager> cache_manager)
    : model_{model}, cache_manager_{cache_manager} {
  std::tie(dflash2_max_drafting_requests_, dflash2_max_verify_rows_) =
      Dflash2ConcurrencyLimits(model_->config_->model.dflash2.max_drafting_requests,
                               model_->config_->model.dflash2.max_verify_rows);
  if (!model_->config_->model.engram.filename.empty() &&
      !cache_manager_->SupportsDynamicBatching()) {
    throw std::runtime_error("Engine Engram requires dynamic batching for packed decoder inputs.");
  }
  const ModelStateManifest manifest{model_->config_->model.decoder};
  has_fixed_state_groups_ = manifest.HasFixedStateGroups();
  const bool has_position_ids = model_->session_info_.HasInput(
      model_->config_->model.decoder.inputs.position_ids);
  if (cache_manager_->SupportsDynamicBatching() && has_position_ids) {
    const auto& position_ids =
        model_->config_->model.decoder.inputs.position_ids;
    const auto position_shape =
        model_->session_info_.GetInputShape(position_ids);
    ValidatePackedPositionIdsInput(
        model_->session_info_.GetInputDataType(position_ids),
        position_shape,
        model_->session_info_.GetInputSymbolicShape(position_ids));
    if (position_shape.size() == 2 && !model_->vision_ &&
        (!model_->config_->model.vision.filename.empty() ||
         !model_->config_->model.vision.pipeline.empty() ||
         !model_->config_->model.speech.filename.empty())) {
      throw std::runtime_error(
          "Packed [3, num_tokens] position_ids support text-only models; "
          "multimodal coordinates are not supported by the Engine.");
    }
    position_planes_ = PackedPositionIdPlanes(*model_);
  }
  // Of the inputs, only the token ids and the tree may depend on the drafts.
  gates_draft_trees_ = !has_fixed_state_groups_ && !has_position_ids && model_->config_->model.engram.filename.empty() &&
                       !model_->config_->model.decoder.inputs.tree_parent_ids.empty() &&
                       model_->config_->model.decoder.inputs.rotary_position_ids.empty();
  if (IsGraphCaptureEnabled(model_->config_->model.decoder.session_options) &&
      cache_manager_->SupportsDynamicBatching()) {
    // The scheduler clamps every request's draft width to what the cache can roll back, and a
    // verify step runs one token plus those drafts. A per-request speculative option can raise the
    // width above the config default, so the cache's ceiling is what the buffers have to cover.
    graph_buffers_ = std::make_unique<VarlenGraphBuffers>(
        *model_, position_planes_,
        1 + std::max(cache_manager_->MaxDraftTokensPerStep(),
                     model_->config_->model.decoder.inputs.tree_parent_ids.empty()
                         ? 0
                         : cache_manager_->MaxDraftTreeTokensPerStep()));
    graph_buffers_->graph_ids.SetTimingWarmupRuns(
        GraphTimingWarmupRuns(model_->config_->model.decoder.session_options));
  }
  if (model_->p_device_kvcache_ && model_->p_device_kvcache_->GetType() == DeviceType::CUDA) {
    elastic_coordinator_ = ElasticKvMoeCoordinator::ForDevice(model_->p_device_kvcache_);
  }
}

SimpleDecoder::~SimpleDecoder() {
#if ORT_API_VERSION >= 27
  // The session outlives this decoder and keeps every graph it captured, so the graphs have to go
  // before the buffers whose addresses they recorded. Destructors must not throw.
  if (graph_buffers_ && model_->session_decoder_) {
    for (auto* session : {model_->session_decoder_.get()}) {
      if (!session) {
        continue;
      }
      for (const int annotation_id : graph_buffers_->graph_ids.AssignedIds()) {
        try {
          session->ReleaseCapturedGraph(annotation_id);
        } catch (...) {
          if (g_log.enabled && g_log.graph_capture) {
            Log("graph_capture") << "ReleaseCapturedGraph(id=" << annotation_id << ") failed"
                                 << std::endl;
          }
        }
      }
    }
  }
#endif
}

namespace {

// A step can be captured only if it looks like every other step the graph will serve: the same
// number of new tokens for every sequence. Prefill and chunked-prefill steps carry a variable number
// of tokens and are shaped differently from run to run, so they always execute eagerly. Returns the
// shared per-request token count, or zero when the step cannot be captured.
size_t UniformDecodeTokenCount(ScheduledRequests& scheduled_requests) {
  size_t tokens_per_request = 0;
  for (auto& request : scheduled_requests) {
    const size_t token_count = request->ScheduledTokenCount();
    if (request->IsPrefill() || token_count == 0) {
      return 0;
    }
    if (tokens_per_request == 0) {
      tokens_per_request = token_count;
    } else if (tokens_per_request != token_count) {
      return 0;
    }
  }
  return tokens_per_request;
}

// The scheduler already proved a capture-eligible plan is uniform, so any row carries the count.
size_t PlanDecodeTokenCount(const StepPlan& plan) {
  if (!plan.graph_capture_eligible || plan.requests.empty()) {
    return 0;
  }
  return plan.requests.front().unprocessed_token_count;
}

}  // namespace

void SimpleDecoder::LogGraphDecision(size_t batch_size, size_t tokens_per_request,
                                     const ExecutionContext& context, int annotation_id,
                                     GraphFallback fallback, size_t known_shapes) {
  const size_t shapes = graph_buffers_ ? graph_buffers_->graph_ids.size() : 0;
  const bool new_shape = shapes != known_shapes;
  const bool reason_changed = fallback != last_fallback_;
  last_fallback_ = fallback;
  if (!g_log.enabled || !g_log.graph_capture || (!new_shape && !reason_changed)) {
    return;
  }
  auto& stream = Log("graph_capture");
  stream << "decode batch=" << batch_size << " tokens_per_request=" << tokens_per_request
         << " block_table_columns=" << context.block_table_columns
         << " state_binding=" << context.fixed_state_binding_key
         << " state_domain=" << context.fixed_state_binding_domain << " -> ";
  switch (fallback) {
    case GraphFallback::kCaptured:
      stream << "graph id " << annotation_id;
      break;
    case GraphFallback::kDisabled:
      stream << "eager (graph capture not enabled for this decoder)";
      break;
    case GraphFallback::kNonUniformStep:
      stream << "eager (prefill, unread committed tokens, or non-uniform token counts)";
      break;
    case GraphFallback::kPartialSpeculativeStep:
      stream << "eager (truncated end-of-turn speculative verification step)";
      break;
    case GraphFallback::kStepTooWide:
      stream << "eager (step exceeds the persistent buffers: max_batch_size="
             << graph_buffers_->max_batch_size
             << " max_query_tokens=" << graph_buffers_->max_query_tokens
             << " max_token_rows=" << graph_buffers_->max_token_rows << ")";
      break;
    case GraphFallback::kUnknownBindingLayout:
      stream << "eager (extra or fixed bindings have no persistent layout identity)";
      break;
    case GraphFallback::kUncapturableShape:
      stream << "eager ("
             << (shapes >= GraphAnnotationIds::kMaxCapturedShapes ? "shape budget exhausted"
                                                                  : "shape has no annotation key")
             << ")";
      break;
  }
  stream << " [" << shapes << "/" << GraphAnnotationIds::kMaxCapturedShapes << " shapes assigned]"
         << std::endl;
}

std::optional<GraphAnnotationIds::Key> SimpleDecoder::GraphKeyForContext(
    size_t batch_size, size_t tokens_per_request, const ExecutionContext& context,
    const OrtSession* default_session) {
  const bool has_extras = !context.extra_inputs.empty() || !context.extra_outputs.empty() ||
                          !context.extra_input_names.empty() || !context.extra_output_names.empty();
  if ((has_extras && context.extra_binding_layout_key == 0) ||
      (!context.fixed_state_bindings.empty() && context.fixed_state_binding_key == 0 &&
       context.extra_binding_layout_key == 0)) {
    return std::nullopt;
  }
  return DecodeGraphKey(batch_size, tokens_per_request, context.block_table_columns,
                        context.fixed_state_binding_key, context.fixed_state_binding_domain,
                        context.decoder_session ? context.decoder_session : default_session,
                        context.indexshare_decode, context.extra_binding_layout_key);
}

void SimpleDecoder::Decode(ScheduledRequests& scheduled_requests,
                           ExecutionContext& context) {
  const size_t tokens_per_request = context.plan
                                        ? PlanDecodeTokenCount(*context.plan)
                                        : UniformDecodeTokenCount(scheduled_requests);
  // -1 tells the CUDA EP to run eagerly. Otherwise every distinct decode shape gets its own
  // annotation id: the EP runs that id eagerly before capture, then replays the captured graph.
  // The id also covers the fixed-state binding layout, whose device
  // addresses move when the persistent bank flips.
  size_t steady_verify_tokens = 1;
  if (!model_->config_->model.dflash2.filename.empty() &&
      model_->config_->model.dflash2.num_draft_tokens > 0 && scheduled_requests.size() > 0) {
    const int64_t seq_len =
        scheduled_requests.size() == 1 ? scheduled_requests[0]->ProcessedSequenceLength() : 0;
    const size_t cfg_draft_cap =
        EffectiveUbTreeDraftCap(*model_->config_, scheduled_requests.size(), seq_len);
    const size_t steady_drafts = std::min({cache_manager_->MaxDraftTokensPerStep(),
                                           cfg_draft_cap,
                                           static_cast<size_t>(scheduled_requests[0]->SpeculativeOptions().max_draft_tokens)});
    steady_verify_tokens = steady_drafts + 1;
    const size_t sched_cap = model_->config_->engine.dynamic_batching
                                 ? model_->config_->engine.dynamic_batching->max_scheduled_tokens
                                 : 0;
    if (sched_cap != 0) {
      steady_verify_tokens = std::min(steady_verify_tokens,
                                      std::max<size_t>(1, sched_cap / scheduled_requests.size()));
    }
    // A capped multi-request step verifies at most its concurrency cap's drafts per request.
    const size_t concurrency_cap = Dflash2ConcurrencyDraftCap(
        scheduled_requests.size(), dflash2_max_drafting_requests_, dflash2_max_verify_rows_);
    if (concurrency_cap < steady_verify_tokens) {
      steady_verify_tokens = concurrency_cap + 1;
    }
  }
  const auto& dflash2 = model_->config_->model.dflash2;
  const size_t num_draft_tokens = dflash2.num_draft_tokens > 0 ? static_cast<size_t>(dflash2.num_draft_tokens) : 0;
  const auto adaptive_buckets = BlockDrafter::AdaptiveDraftBuckets(num_draft_tokens);
  const bool adaptive_verify_width =
      steady_verify_tokens == num_draft_tokens + 1 && tokens_per_request > 1 && scheduled_requests.size() > 0 &&
      std::find(adaptive_buckets.begin(), adaptive_buckets.end(), tokens_per_request - 1) != adaptive_buckets.end() &&
      BlockDrafter::IsAdaptiveDraftEnabled(dflash2, scheduled_requests.size(),
                                           scheduled_requests[0]->TurnPolicy().IsGreedy(), steady_verify_tokens - 1);

  const size_t known_shapes = graph_buffers_ ? graph_buffers_->graph_ids.size() : 0;
  GraphAnnotationIds::Annotation* annotation = nullptr;
  GraphFallback fallback = GraphFallback::kCaptured;
  if (graph_buffers_ == nullptr) {
    fallback = GraphFallback::kDisabled;
  } else if (tokens_per_request == 0) {
    fallback = GraphFallback::kNonUniformStep;
  } else if (!graph_buffers_->Fits(scheduled_requests.size(), tokens_per_request)) {
    fallback = GraphFallback::kStepTooWide;
  } else if (steady_verify_tokens > 1 && tokens_per_request > 1 &&
             tokens_per_request < steady_verify_tokens && !adaptive_verify_width &&
             !IsAdaptiveUbTreeStep(model_->config_->model.dflash2, scheduled_requests.size(), steady_verify_tokens,
                                   tokens_per_request)) {
    // Partial DFlash2 verification widths (2..steady_verify_tokens-1) only occur on truncated tail
    // steps at the end of a turn; running them eagerly avoids one-shot 1600-node graph captures.
    // Adaptive verify buckets (BlockDrafter::AdaptiveDraftBuckets) and an adaptive UBTree's smaller tree stay
    // graph-captured.
    fallback = GraphFallback::kPartialSpeculativeStep;
  } else {
    const auto key = GraphKeyForContext(scheduled_requests.size(), tokens_per_request,
                                        context, model_->session_decoder_.get());
    if (key) {
      annotation = graph_buffers_->graph_ids.GetOrAssign(*key);
    } else if ((!context.extra_inputs.empty() || !context.extra_outputs.empty() ||
                !context.fixed_state_bindings.empty())) {
      fallback = GraphFallback::kUnknownBindingLayout;
    }
    if (!annotation && fallback != GraphFallback::kUnknownBindingLayout) {
      fallback = GraphFallback::kUncapturableShape;
    }
  }
  const bool capture = annotation != nullptr;
  const int annotation_id = capture ? annotation->id : -1;
  LogGraphDecision(scheduled_requests.size(), tokens_per_request, context, annotation_id, fallback,
                   known_shapes);

  auto* deferred = context.deferred_tree;
  if (deferred) {
    // The host must not wait for the device before it opens the gate, which only the replay of a graph is known not to do.
    deferred->gated = capture && annotation->warmup_runs_remaining == 0 && gates_draft_trees_ &&
                      (!model_->cpu_embedding_ || model_->cpu_embedding_->TakesDeviceIds(*model_->p_device_inputs_));
    if (!deferred->gated) deferred->resolve();
  }
  // Whatever happens, the device does not wait for a gate that nobody opens.
  struct GateOpener {
    DeferredDraftTree* gate;
    ~GateOpener() {
      if (gate) gate->exchange->OpenGate(gate->ticket);
    }
  } gate_opener{deferred && deferred->gated ? deferred : nullptr};
  std::unique_ptr<DecoderIO> decoder_state;
  if (!cache_manager_->SupportsDynamicBatching()) {
    decoder_state = std::make_unique<StaticBatchDecoderIO>(
        model_, scheduled_requests, cache_manager_);
  } else if (has_fixed_state_groups_) {
    decoder_state = std::make_unique<HybridDecoderIO>(
        model_, scheduled_requests, cache_manager_, context,
        capture ? graph_buffers_.get() : nullptr, position_planes_,
        &embedding_workspace_, &decode_workspace_);
  } else {
    decoder_state = std::make_unique<VarlenDecoderIO>(
        model_, scheduled_requests, cache_manager_, &context,
        capture ? graph_buffers_.get() : nullptr, position_planes_,
        &embedding_workspace_, &decode_workspace_);
  }

  if (IsGraphCaptureEnabled(model_->config_->model.decoder.session_options) &&
      cache_manager_->SupportsDynamicBatching()) {
    context.run_options->AddConfigEntry("gpu_graph_id", std::to_string(annotation_id).c_str());
    // Every consumer of a captured step's outputs runs on the session's CUDA stream, and the first
    // host read of them (the sampled token ids) synchronizes that stream. Skipping the end-of-run
    // synchronization lets that work queue behind the graph instead of waiting for the device.
    if (capture && model_->p_device_->GetType() == DeviceType::CUDA) {
      context.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
  }

  if (context.extra_input_names.size() != context.extra_inputs.size() ||
      context.extra_output_names.size() != context.extra_outputs.size()) {
    throw std::runtime_error("Extra decoder binding names and tensors do not match.");
  }
  decoder_state->input_names_.insert(decoder_state->input_names_.end(), context.extra_input_names.begin(), context.extra_input_names.end());
  decoder_state->inputs_.insert(decoder_state->inputs_.end(), context.extra_inputs.begin(), context.extra_inputs.end());
  decoder_state->output_names_.insert(decoder_state->output_names_.end(), context.extra_output_names.begin(), context.extra_output_names.end());
  decoder_state->outputs_.insert(decoder_state->outputs_.end(), context.extra_outputs.begin(), context.extra_outputs.end());
  decoder_state->DumpInputs();
  auto* session = context.decoder_session ? context.decoder_session : model_->session_decoder_.get();
  session->Run(context.run_options.get(),
               decoder_state->input_names_.data(),
               decoder_state->inputs_.data(),
               decoder_state->input_names_.size(),
               decoder_state->output_names_.data(),
               decoder_state->outputs_.data(),
               decoder_state->output_names_.size());
  if (gate_opener.gate) {
    deferred->resolve();
    VarlenDecoderIO::WriteDeferredInputs(*scheduled_requests[0], *deferred);
    deferred->exchange->OpenGate(deferred->ticket);
  }
  context.target_graph_warmup = capture && annotation->NoteSuccessfulRun();
  cache_manager_->OnDecodeComplete();
  decoder_state->DumpOutputs();

  if (!target_warmup_reported_ && elastic_coordinator_ &&
      scheduled_requests.size() > 0 && !scheduled_requests[0]->IsPrefill()) {
    if (!graph_buffers_ || fallback == GraphFallback::kDisabled ||
        fallback == GraphFallback::kUnknownBindingLayout ||
        fallback == GraphFallback::kStepTooWide ||
        fallback == GraphFallback::kUncapturableShape) {
      target_warmup_reported_ = true;
      elastic_coordinator_->NoteTargetDecodeReady(model_.get(), true);
    } else if (capture && annotation_id > 0) {
      ++captured_graph_runs_[annotation_id];
      const size_t required_banks = has_fixed_state_groups_ ? 2u : 1u;
      size_t captured_banks = 0;
      for (const auto& [id, runs] : captured_graph_runs_) {
        (void)id;
        if (runs >= 2u) ++captured_banks;
      }
      if (captured_banks >= required_banks) {
        target_warmup_reported_ = true;
        elastic_coordinator_->NoteTargetDecodeReady(model_.get(), true);
      }
    }
  }

  scheduled_requests.AddDecoderState(std::move(decoder_state));
}

}  // namespace Generators
