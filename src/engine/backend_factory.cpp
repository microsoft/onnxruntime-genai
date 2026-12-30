// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "backend_factory.h"
#include "../ep/cuda/state_update_replay_desc.h"
#include "../logging.h"
#include "../models/env_utils.h"
#include "../models/model_state_manifest.h"
#include "../models/model_type.h"
#include "../models/qwen4_graph.h"
#include "../models/nemotron_bolt.h"
#include "nemotron_bolt_executor.h"
#include "qwen4_graph_executor.h"
#include "decoders/varlen_decoder_io.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace Generators {
namespace {

size_t CheckedMtpAdd(size_t left, size_t right) {
  if (right > std::numeric_limits<size_t>::max() - left)
    throw std::runtime_error("MTP scratch memory bytes overflow size_t.");
  return left + right;
}

size_t CheckedMtpMultiply(size_t left, size_t right) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    throw std::runtime_error("MTP scratch memory bytes overflow size_t.");
  return left * right;
}

size_t IndexShareScratchBytes(const DecoderOnly_Model& model, size_t max_batch) {
  const auto& indexshare = model.index_share_config_;
  const size_t stages = static_cast<size_t>(indexshare.max_draft_tokens - 1);
  const size_t extend_rows = CheckedMtpMultiply(max_batch, static_cast<size_t>(indexshare.max_draft_tokens) + 1);
  const size_t output_capacity = CheckedMtpAdd(static_cast<size_t>(indexshare.base_capacity), stages);
  const size_t batch_ints = CheckedMtpAdd(
      CheckedMtpAdd(CheckedMtpAdd(static_cast<size_t>(indexshare.base_capacity), 2), std::max(size_t{1}, stages)),
      CheckedMtpMultiply(stages, CheckedMtpAdd(output_capacity, 5)));
  const size_t ints = CheckedMtpAdd(
      CheckedMtpMultiply(extend_rows, CheckedMtpAdd(output_capacity, 3)),
      CheckedMtpMultiply(max_batch, batch_ints));
  const size_t projection_rows = CheckedMtpAdd(extend_rows, CheckedMtpMultiply(stages, max_batch));
  size_t bytes = CheckedMtpAdd(CheckedMtpMultiply(ints, sizeof(int32_t)),
                               CheckedMtpMultiply(projection_rows, sizeof(int64_t)));
  const auto& decoder = model.config_->model.decoder;
  size_t update_bank_bytes = 0;
  if (decoder.state_groups) {
    for (const auto& group : *decoder.state_groups) {
      if (!group.state_update) continue;
      std::vector<std::string> templates;
      using Kind = Config::Model::Decoder::StateGroupKind;
      if (group.kind == Kind::FixedIndexer) {
        templates.push_back(decoder.outputs.state_update_indexer_names);
      } else if (group.kind == Kind::FixedConv) {
        templates.push_back(decoder.outputs.state_update_conv_value_names);
      } else if (group.kind == Kind::FixedPle) {
        templates.push_back(decoder.outputs.state_update_ple_token_names);
        templates.push_back(decoder.outputs.state_update_ple_conv_value_names);
      }
      for (const auto& output_template : templates) {
        if (output_template.empty()) continue;
        for (int layer : group.layer_ids) {
          std::string name = output_template;
          const auto placeholder = name.find("%d");
          if (placeholder != std::string::npos) name.replace(placeholder, 2, std::to_string(layer));
          const auto shape = model.session_info_.GetOutputShape(name);
          size_t row_elements = 1;
          for (size_t axis = 1; axis < shape.size(); ++axis) {
            if (shape[axis] <= 0) throw std::runtime_error("IndexShare state-update scratch requires static non-batch geometry.");
            row_elements = CheckedMtpMultiply(row_elements, static_cast<size_t>(shape[axis]));
          }
          update_bank_bytes = CheckedMtpAdd(update_bank_bytes, CheckedMtpMultiply(
                                                                   max_batch, CheckedMtpMultiply(row_elements, Ort::SizeOf(model.session_info_.GetOutputDataType(name)))));
        }
      }
    }
  }
  const size_t state_bytes = CheckedMtpAdd(
      CheckedMtpMultiply(2, FixedStatePool::StateBankBytes(model, max_batch)), update_bank_bytes);
  return CheckedMtpAdd(bytes, CheckedMtpMultiply(stages, state_bytes));
}

}  // namespace

size_t TreeCompactionReservedBytes(const Model& model) {
  if ((model.config_->model.dflash2.tree_budget <= 0 &&
       model.config_->model.decoder.inputs.tree_parent_ids.empty()) ||
      !model.p_device_kvcache_ ||
      model.p_device_kvcache_->GetType() != DeviceType::CUDA) {
    return 0;
  }
  // One commit compacts the key, value, key-scale and value-scale rows of every paged layer plus
  // the packed auxiliary hidden states. CUDA lazily allocates that descriptor array on the first
  // commit, after automatic sizing has handed free memory to the KV pool, so the largest array is
  // reserved up front, rounded up to the 2 MiB driver allocation granularity.
  constexpr size_t kDriverAllocationGranularity = size_t{2} << 20;
  const size_t layers = static_cast<size_t>(std::max(0, model.config_->model.decoder.num_hidden_layers));
  const size_t descriptor_bytes =
      CheckedMtpMultiply(CheckedMtpAdd(CheckedMtpMultiply(4, layers), 1), sizeof(TableRowCompactionDesc));
  const auto rounded_allocation = [](size_t bytes) {
    return CheckedMtpMultiply(
        CheckedMtpAdd(bytes, kDriverAllocationGranularity - 1) / kDriverAllocationGranularity,
        kDriverAllocationGranularity);
  };
  const auto& batching = model.config_->engine.dynamic_batching;
  const size_t replay_bytes = batching
                                  ? CheckedMtpMultiply(
                                        CheckedMtpMultiply(batching->max_batch_size,
                                                           FixedStatePool::MaxReplayDescriptorsPerRequest(model)),
                                        sizeof(cuda::StateUpdateReplayDescGpu))
                                  : 0;
  // Replay and compaction retain separate arrays, but growth releases the previous array first.
  return CheckedMtpAdd(rounded_allocation(descriptor_bytes), rounded_allocation(replay_bytes));
}

namespace {

EngineDependencies CreateDecoderDependencies(std::shared_ptr<Model> model, const EnginePreemptionOptions& preemption) {
  const auto* decoder = dynamic_cast<const DecoderOnly_Model*>(model.get());
  if (decoder && !decoder->rope_context_input_.empty()) {
    throw std::runtime_error(
        "Engine does not support the explicit LongRoPE context contract; use Generator instead.");
  }
  // The static batch decoder rebuilds its contiguous cache from the whole sequence every step, so
  // it cannot resume a half-written prompt. Reject a model that configures chunking here rather
  // than surfacing it once a Request is already being admitted.
  if (!model->config_->engine.dynamic_batching &&
      model->config_->search.chunk_size.value_or(0) != 0) {
    throw std::runtime_error(
        "search.chunk_size requires dynamic batching; the static batch scheduler cannot chunk a "
        "prefill.");
  }
  std::shared_ptr<DecoderOnly_Model> mtp_model;
  size_t mtp_bytes_per_block = 0;
  if (model->config_->model.mtp.IsEnabled()) {
    if (!model->config_->engine.dynamic_batching) {
      throw std::runtime_error("An Engine-hosted MTP head requires dynamic batching.");
    }
    auto& target_hidden_states =
        model->config_->model.decoder.outputs.hidden_states;
    target_hidden_states = model->config_->model.mtp.main_hidden_states;
    mtp_model = std::make_shared<DecoderOnly_Model>(
        CreateMtpDecoderConfig(*model->config_), GetOrtEnv());
    mtp_model->InitializeIndexShare(model->config_->model.mtp.index_share, GetOrtEnv());
    ValidateMtpModelCompatibility(
        *model->config_, model->session_info_, mtp_model->session_info_);
    mtp_bytes_per_block = PagedKeyValueCacheBytesPerBlock(mtp_model);
    // The head consumes the target decoder's packed hidden states, so the target must emit them.
    model->config_->engine.hidden_states_output_required = true;
  }

  std::unique_ptr<Dflash2Drafter> dflash2_drafter;
  std::shared_ptr<Dflash2Model> dflash2_model;
  size_t dflash2_bytes_per_block = 0;
  size_t dflash2_reserved_memory_bytes = 0;
  size_t dflash2_max_batch_size = 0;
  size_t dflash2_pool_blocks = 0;
  size_t dflash2_prefix_checkpoint_bytes = 0;
  bool dflash2_prefix_checkpoints_enabled = false;
  const auto dflash2_cache = Dflash2Drafter::DescribeCache(*model->config_);
  using DraftCacheLayout = Dflash2Drafter::CacheDescription::Layout;
  using DraftPrefixReuse = Dflash2Drafter::CacheDescription::PrefixReuse;
  if (dflash2_cache.layout != DraftCacheLayout::None) {
    if (!model->config_->engine.dynamic_batching) {
      throw std::runtime_error("An Engine-hosted DFlash 2 drafter requires dynamic batching.");
    }
    auto& dflash2 = model->config_->model.dflash2;
    auto& target_aux_output = model->config_->model.decoder.outputs.aux_hidden_states;
    if (dflash2.main_aux_hidden_states.empty()) {
      dflash2.main_aux_hidden_states = target_aux_output;
    }
    if (dflash2.main_aux_hidden_states.empty()) {
      throw std::runtime_error(
          "model.dflash2.main_aux_hidden_states must name a main-model output.");
    }
    target_aux_output = dflash2.main_aux_hidden_states;
    if (!model->session_info_.HasOutput(target_aux_output)) {
      throw std::runtime_error(
          "model.dflash2.main_aux_hidden_states must name a main-model output.");
    }

    const auto& batching = *model->config_->engine.dynamic_batching;
    const size_t paged_block_size = static_cast<size_t>(batching.block_size);
    dflash2_max_batch_size = static_cast<size_t>(batching.max_batch_size);
    auto decoder_model = std::dynamic_pointer_cast<DecoderOnly_Model>(model);
    auto dflash2_config = CreateDflash2Config(*model->config_);
    // A windowed DFlash 2 drafter builds well-formed ring metadata, so it skips the PagedAttention
    // input sanitizer by default: logical row counts are preserved, which lets multi-slot decode
    // steps pad to one captured graph. ORT_PAGED_ATTENTION_SKIP_SANITIZER=0 or an explicit session
    // entry overrides this; full-attention and DSpark drafters keep ONNX Runtime's default.
    if (Ort::runtime_api_version >= 32 && dflash2_cache.layout == DraftCacheLayout::Ring &&
        !dflash2.is_dspark) {
      bool skip_sanitizer = true;
      GetEnv("ORT_PAGED_ATTENTION_SKIP_SANITIZER", skip_sanitizer);
      auto& entries = dflash2_config->model.decoder.session_options.config_entries;
      constexpr std::string_view kLengthPolicy = "session.paged_attention.skip_input_sanitizer";
      if (skip_sanitizer &&
          std::none_of(entries.begin(), entries.end(),
                       [&](const auto& option) { return option.first == kLengthPolicy; })) {
        entries.emplace_back(std::string{kLengthPolicy}, "1");
      }
    }
    dflash2_model = std::make_shared<Dflash2Model>(
        std::move(dflash2_config), GetOrtEnv(),
        decoder_model ? decoder_model->cpu_embedding_ : nullptr);
    const auto dflash2_cache_type = ValidateDflash2ModelCompatibility(
        *model->config_, model->session_info_, dflash2_model->session_info_, paged_block_size);
    model->config_->engine.aux_hidden_states_output_required = true;
    const bool uses_amdgpu_kv_cache = dflash2_model->UsesAmdgpuKvCache();
    dflash2_pool_blocks = Dflash2Drafter::PoolBlocks(
        *model->config_, paged_block_size, dflash2_max_batch_size, uses_amdgpu_kv_cache);
    if (dflash2_cache.layout == DraftCacheLayout::Ring) {
      if (batching.num_blocks.has_value()) {
        // Explicit num_blocks bypasses the free-memory probe. CacheManager validates and deducts
        // this fixed pool before either cache pool is allocated.
        dflash2_reserved_memory_bytes = Dflash2Drafter::PoolBytes(
            *model->config_, paged_block_size, dflash2_pool_blocks, dflash2_cache_type);
      } else {
        // Automatic sizing measures free memory after allocating the fixed drafter pool.
        dflash2_drafter = std::make_unique<Dflash2Drafter>(
            dflash2_model, paged_block_size, dflash2_pool_blocks, dflash2_max_batch_size);
      }
    } else {
      // A full-attention drafter mirrors the target pool, so it is billed per target block instead
      // and built below once the target pool's block count is known.
      dflash2_bytes_per_block =
          Dflash2Drafter::BytesPerBlock(*model->config_, paged_block_size, dflash2_cache_type);
      dflash2_reserved_memory_bytes = Dflash2Drafter::FullAttentionReservedBytes(
          paged_block_size, static_cast<size_t>(dflash2.block_size),
          dflash2_max_batch_size, dflash2_bytes_per_block);
    }
    if (dflash2_model->cpu_embedding_) {
      const size_t embedding_bytes = Dflash2Drafter::EmbeddingReservedBytes(
          dflash2_max_batch_size, static_cast<size_t>(dflash2.block_size),
          static_cast<size_t>(dflash2_model->cpu_embedding_->hidden_size_),
          dflash2_model->cpu_embedding_->type_);
      if (embedding_bytes > std::numeric_limits<size_t>::max() - dflash2_reserved_memory_bytes) {
        throw std::runtime_error("DFlash 2 reserved memory bytes overflow size_t.");
      }
      dflash2_reserved_memory_bytes += embedding_bytes;
    }
    if (dflash2_cache.prefix_reuse == DraftPrefixReuse::Snapshot && mtp_bytes_per_block == 0 &&
        ModelStateManifest{model->config_->model.decoder}.HasFixedStateGroups() &&
        ResolvePrefixCachingEnabled(model, /*auxiliary_bytes_per_block=*/0)) {
      dflash2_prefix_checkpoint_bytes = Dflash2Drafter::PrefixCheckpointBytes(
          *model->config_, paged_block_size, dflash2_cache_type, uses_amdgpu_kv_cache);
    }
  }

  if (dflash2_bytes_per_block > std::numeric_limits<size_t>::max() - mtp_bytes_per_block) {
    throw std::runtime_error("Engine auxiliary cache bytes per block overflow size_t.");
  }
  // SimpleDecoder allocates its persistent capture buffers only after the cache has chosen its
  // block count, so the automatic free-memory probe has to know about them or the paged pool claims
  // the memory they still need. IndexShare's selection and per-stage state scratch are also priced
  // here, even without graph capture. Sizing uses the engine-wide draft ceiling, which is at least what
  // each decoder will ask for. An explicit num_blocks is the caller pinning the pool, so it is left
  // alone.
  size_t graph_buffer_reserved_bytes = 0;
  if (model->config_->engine.dynamic_batching &&
      !model->config_->engine.dynamic_batching->num_blocks.has_value()) {
    const auto reserve_for = [](const std::shared_ptr<Model>& decoder) -> size_t {
      if (!decoder || !IsGraphCaptureEnabled(decoder->config_->model.decoder.session_options)) {
        return 0;
      }
      const bool tree_mode = decoder->config_->model.dflash2.tree_budget > 0 ||
                             !decoder->config_->model.decoder.inputs.tree_parent_ids.empty();
      return VarlenGraphBufferBytes(*decoder, PackedPositionIdPlanes(*decoder),
                                    MaxDraftTokensPerStepCeiling(tree_mode) + 1);
    };
    graph_buffer_reserved_bytes = reserve_for(model) + reserve_for(mtp_model);
    if (mtp_model) {
      const size_t max_batch = model->config_->engine.dynamic_batching->max_batch_size;
      const size_t scratch_bytes = mtp_model->index_share_config_.base_capacity > 0
                                       ? IndexShareScratchBytes(*mtp_model, max_batch)
                                       : CheckedMtpMultiply(2, FixedStatePool::StateBankBytes(*mtp_model, max_batch));
      graph_buffer_reserved_bytes = CheckedMtpAdd(graph_buffer_reserved_bytes, scratch_bytes);
    }
    graph_buffer_reserved_bytes =
        CheckedMtpAdd(graph_buffer_reserved_bytes, TreeCompactionReservedBytes(*model));
    if (const auto packed = std::dynamic_pointer_cast<DecoderOnly_Model>(model);
        packed && packed->cpu_embedding_ && model->p_device_ &&
        model->p_device_->GetType() == DeviceType::CUDA) {
      const size_t target_max_tokens = std::max<size_t>(
          256, model->config_->engine.dynamic_batching->max_scheduled_tokens);
      size_t embed_ids_bytes = CheckedMtpMultiply(target_max_tokens, sizeof(int64_t));
      if (dflash2_model && dflash2_model->cpu_embedding_) {
        const size_t drafter_rows = std::max<size_t>(
            256, CheckedMtpMultiply(dflash2_max_batch_size,
                                    static_cast<size_t>(model->config_->model.dflash2.block_size)));
        embed_ids_bytes = CheckedMtpAdd(embed_ids_bytes,
                                        CheckedMtpMultiply(drafter_rows, sizeof(int64_t)));
      }
      graph_buffer_reserved_bytes = CheckedMtpAdd(graph_buffer_reserved_bytes, embed_ids_bytes);
    }
  }
  if (model->config_->engine.dynamic_batching &&
      model->config_->engine.dynamic_batching->device_memory_budget_bytes) {
    const size_t sampler_bytes = model->p_device_scoring_->GetBatchedSamplerInitialAllocationBytes(
        std::max(kDefaultStaticBatchSize, model->config_->engine.dynamic_batching->max_batch_size));
    if (sampler_bytes > std::numeric_limits<size_t>::max() - graph_buffer_reserved_bytes) {
      throw std::overflow_error("Engine startup reserved memory bytes overflow size_t.");
    }
    graph_buffer_reserved_bytes += sampler_bytes;
  }
  if (const auto packed = std::dynamic_pointer_cast<DecoderOnly_Model>(model);
      packed && packed->vision_ && model->config_->engine.dynamic_batching &&
      !model->config_->engine.dynamic_batching->num_blocks.has_value() &&
      packed->vision_->device == model->p_device_kvcache_) {
    const auto media_bytes = model->config_->engine.dynamic_batching->media_device_bytes;
    if (media_bytes > std::numeric_limits<size_t>::max() - graph_buffer_reserved_bytes)
      throw std::overflow_error("Engine media reservation overflows size_t.");
    graph_buffer_reserved_bytes += media_bytes;
  }
  if (graph_buffer_reserved_bytes >
      std::numeric_limits<size_t>::max() - dflash2_reserved_memory_bytes) {
    throw std::runtime_error("Engine reserved memory bytes overflow size_t.");
  }
  std::shared_ptr<CacheManager> cache_manager =
      CacheManager::Create(model, mtp_bytes_per_block + dflash2_bytes_per_block,
                           dflash2_reserved_memory_bytes,
                           dflash2_prefix_checkpoint_bytes,
                           &dflash2_prefix_checkpoints_enabled,
                           graph_buffer_reserved_bytes, preemption.Enabled());
  std::shared_ptr<PrefixSnapshotCache> snapshot_cache;
  const auto& batching = model->config_->engine.dynamic_batching;
  const bool webgpu = model->p_device_kvcache_->GetType() == DeviceType::WEBGPU;
  const bool device_resident = webgpu || (batching && !batching->snapshot_cache.Configured());
  if (webgpu && batching && batching->snapshot_cache.Enabled() && g_log.enabled && g_log.warning) {
    Log("warning",
        "WebGPU does not support tiered prefix snapshot byte budgets; ignoring these limits "
        "and retaining device-resident snapshots subject to count limits.");
  }
  if (IsPrefixCachingRequested(*model->config_) && batching->dflash2_max_snapshots != 0 &&
      (!batching->max_snapshots || *batching->max_snapshots != 0) &&
      (device_resident || batching->snapshot_cache.Enabled())) {
    const auto& limits = batching->snapshot_cache;
    snapshot_cache = std::make_shared<PrefixSnapshotCache>(
        std::array<size_t, 3>{cache_manager->DraftCheckpointVramBytes(),
                              limits.ram_bytes, limits.disk_bytes},
        device_resident ? cache_manager->DraftCheckpointCapacity()
                        : batching->max_snapshots.value_or(std::numeric_limits<size_t>::max()),
        device_resident ? std::filesystem::path{}
                        : std::filesystem::path{fs::path{limits.directory}.c_str()},
        device_resident);
  }
  if (dflash2_model && !dflash2_drafter) {
    const size_t paged_block_size =
        static_cast<size_t>(model->config_->engine.dynamic_batching->block_size);
    if (dflash2_cache.layout == DraftCacheLayout::Ring) {
      dflash2_drafter = std::make_unique<Dflash2Drafter>(
          dflash2_model, paged_block_size, dflash2_pool_blocks, dflash2_max_batch_size);
    } else {
      const auto& dflash2 = model->config_->model.dflash2;
      dflash2_drafter = std::make_unique<Dflash2Drafter>(
          dflash2_model, paged_block_size,
          Dflash2Drafter::FullAttentionPoolBlocks(
              cache_manager->Snapshot().total_blocks, paged_block_size,
              static_cast<size_t>(dflash2.block_size), dflash2_max_batch_size),
          dflash2_max_batch_size);
    }
  }
  if (dflash2_drafter) {
    dflash2_drafter->SetElasticSessionKey(model.get());
  }
  cache_manager->InitializeSnapshotCache(snapshot_cache);
  if (dflash2_drafter && dflash2_cache.prefix_reuse == DraftPrefixReuse::TargetBlocks &&
      cache_manager->PrefixCachingEnabled()) {
    dflash2_drafter->UseTargetBlockTables(
        cache_manager->Snapshot().total_blocks, cache_manager->TargetCachePoolKey());
    dflash2_prefix_checkpoints_enabled = true;
  }
  auto scheduler = Scheduler::Create(model, cache_manager, preemption);
  auto model_executor = ModelExecutor::Create(model, cache_manager);

  std::shared_ptr<CacheManager> mtp_cache_manager;
  std::unique_ptr<ModelExecutor> mtp_model_executor;
  if (mtp_model) {
    // Both decoders cover the same resident request set. Fixing the head to the main pool's block
    // count makes the auxiliary bytes included above exact rather than letting it independently
    // consume another gpu_utilization_factor share of currently free memory.
    mtp_model->config_->engine.dynamic_batching->num_blocks =
        cache_manager->Snapshot().total_blocks;
    mtp_cache_manager = CacheManager::Create(mtp_model);
    mtp_model_executor = ModelExecutor::Create(mtp_model, mtp_cache_manager);
  }

  return EngineDependencies{
      std::move(cache_manager), std::move(scheduler), std::move(model_executor),
      std::move(mtp_model), std::move(mtp_cache_manager), std::move(mtp_model_executor),
      std::move(dflash2_drafter), dflash2_prefix_checkpoints_enabled,
      nullptr, std::move(snapshot_cache)};
}

}  // namespace

void ValidateRecomputePreemptionModel(const Config& config) {
  ValidateRecomputePreemptionModel(config, ResolveEnginePreemptionOptions(config));
}

bool SupportsRecomputePreemptionModel(const Config& config) {
  return config.engine.dynamic_batching &&
         !ModelType::IsQwen4Graph(config.model.type) &&
         config.model.type != "nemotron_bolt" &&
         !ModelStateManifest{config.model.decoder}.HasFixedStateGroups() &&
         !config.model.decoder.sliding_window &&
         !config.model.mtp.IsEnabled() && config.model.dflash2.filename.empty() &&
         config.speculative.ngram_size == 0;
}

void ValidateRecomputePreemptionModel(const Config& config, const EnginePreemptionOptions& preemption) {
  if (preemption.Enabled() && !SupportsRecomputePreemptionModel(config)) {
    throw std::runtime_error(
        "Recompute preemption currently supports only full-attention paged KV; "
        "fixed, sliding-window, model-managed and speculative auxiliary state are unsupported.");
  }
}

BackendCapabilities ResolveBackendCapabilities(
    const Model& model, const CacheManager& cache_manager, const Scheduler& scheduler,
    const ModelExecutor& executor, std::optional<BackendCapabilities> declared) {
  BackendCapabilities resolved;
  const bool transactions = cache_manager.SupportsDynamicBatching();
  const bool own_tokens = executor.SelectsOwnTokens();
  if (transactions && own_tokens) {
    throw std::runtime_error("Backend-selected tokens require the nontransactional Engine execution protocol.");
  }
  resolved.execution_protocol = transactions ? BackendExecutionProtocol::Transactional
                                             : BackendExecutionProtocol::Nontransactional;
  resolved.token_selection = own_tokens ? BackendTokenSelection::Backend
                                        : BackendTokenSelection::Engine;
  resolved.admission = (cache_manager.SupportsContinuousMultiSlotDecoding() &&
                        scheduler.SupportsIndependentSlotAdmission())
                           ? BackendAdmission::IndependentSlots
                           : BackendAdmission::WholeBatch;
  resolved.kv_storage = transactions ? BackendKvStorage::Paged
                                     : (own_tokens ? BackendKvStorage::PersistentContiguous
                                                   : BackendKvStorage::RebuiltContiguous);
  if (own_tokens) {
    resolved.additional_state = BackendAdditionalState::PrivateBanks;
    resolved.continuation = BackendContinuation::ReplayHistory;
    resolved.supports_sampling = executor.SupportsSampling();
    resolved.supports_penalties = false;
    resolved.supports_min_generated_tokens = false;
    resolved.supports_guidance = false;
    resolved.supports_greedy_whole_turn_guidance = executor.SupportsGreedyWholeTurnGuidance();
  } else if (ModelStateManifest{model.config_->model.decoder}.HasFixedStateGroups()) {
    resolved.additional_state = BackendAdditionalState::FixedPools;
  }
  resolved.recovery = transactions ? BackendRecovery::TransactionalRollback
                                   : BackendRecovery::FatalAfterExecution;
  resolved.prefix_reuse = cache_manager.PrefixMetrics() != nullptr;
  resolved.supports_stop_strings = transactions || own_tokens;
  resolved.supports_per_turn_seed = transactions && scheduler.SupportsTransactionalSamplerState();
  resolved.supports_delimited_guidance = transactions && !own_tokens;
  resolved.max_slots = cache_manager.MaxBatchSize();
  resolved.max_result_tokens = own_tokens || transactions ? kMaxGeneratedTokensPerStep : 1;

  const auto& engine = model.config_->engine;
  if (engine.dynamic_batching) {
    const auto& batching = *engine.dynamic_batching;
    resolved.configured_max_batch_size = batching.max_batch_size;
    resolved.max_scheduled_tokens = batching.max_scheduled_tokens;
    const size_t block_count = cache_manager.TargetBlockCount();
    const size_t block_size = cache_manager.TargetBlockSize();
    if (block_count != 0 && block_size != 0) {
      if (block_count > (std::numeric_limits<uint64_t>::max() - 1) / block_size) {
        throw std::overflow_error("Engine max_request_length exceeds uint64_t.");
      }
      const uint64_t cache_limit = static_cast<uint64_t>(block_count) * block_size + 1;
      resolved.max_request_length = std::min<uint64_t>(
          static_cast<uint64_t>(model.config_->model.context_length), cache_limit);
    }
  } else {
    resolved.configured_max_batch_size = engine.static_batching
                                             ? engine.static_batching->max_batch_size
                                             : kDefaultStaticBatchSize;
  }
  if (!transactions) {
    if (const size_t rows = cache_manager.MaxStaticBatchSize()) {
      resolved.configured_max_batch_size = rows;
    }
    resolved.max_request_length = cache_manager.MaxStaticRequestLength();
    if (resolved.max_request_length != 0 && model.config_->model.context_length > 0) {
      resolved.max_request_length = std::min<uint64_t>(
          resolved.max_request_length,
          static_cast<uint64_t>(model.config_->model.context_length));
    }
  }

  if (!declared) return resolved;
  const auto& explicit_capabilities = *declared;
  if (explicit_capabilities.UsesTransactions() != transactions ||
      explicit_capabilities.SelectsOwnTokens() != own_tokens) {
    throw std::runtime_error("Engine backend capabilities contradict its cache/executor execution protocol.");
  }
  if (explicit_capabilities.max_slots == 0 ||
      explicit_capabilities.max_slots != cache_manager.MaxBatchSize() ||
      explicit_capabilities.max_result_tokens == 0 ||
      explicit_capabilities.max_result_tokens > kMaxGeneratedTokensPerStep ||
      (!own_tokens && !transactions && explicit_capabilities.max_result_tokens != 1)) {
    throw std::runtime_error("Engine backend capabilities contradict its effective execution limits.");
  }
  if (explicit_capabilities.SupportsIndependentAdmission() &&
      explicit_capabilities.max_slots > 1 &&
      (!cache_manager.SupportsContinuousMultiSlotDecoding() ||
       !scheduler.SupportsIndependentSlotAdmission())) {
    throw std::runtime_error("Engine backend capabilities require unsupported independent slot admission.");
  }
  if ((explicit_capabilities.supports_per_turn_seed && !resolved.supports_per_turn_seed) ||
      (explicit_capabilities.supports_stop_strings && !resolved.supports_stop_strings) ||
      (explicit_capabilities.supports_delimited_guidance && !resolved.supports_delimited_guidance) ||
      (explicit_capabilities.supports_greedy_whole_turn_guidance && !resolved.supports_greedy_whole_turn_guidance) ||
      (explicit_capabilities.prefix_reuse && !resolved.prefix_reuse) ||
      (!transactions && explicit_capabilities.recovery == BackendRecovery::TransactionalRollback) ||
      // Zero declares no limit of its own (the model's search limit applies), which a finite cache cannot honor.
      (resolved.max_request_length != 0 &&
       (explicit_capabilities.max_request_length == 0 ||
        explicit_capabilities.max_request_length > resolved.max_request_length))) {
    throw std::runtime_error("Engine backend capabilities exceed its collaborators' supported features or capacity.");
  }
  return explicit_capabilities;
}

EngineBackendBundle CreateEngineBackend(std::shared_ptr<Model> model, const ExperimentalEngineOptions& options) {
  if (!model) throw std::invalid_argument("Engine backend construction requires a model.");
  const auto preemption = ResolveEnginePreemptionOptions(*model->config_, options);
  ValidateRecomputePreemptionModel(*model->config_, preemption);
  auto& batching = model->config_->engine.dynamic_batching;
  if (batching && batching->device_memory_budget_bytes &&
      !std::dynamic_pointer_cast<Qwen4GraphModel>(model) &&
      !std::dynamic_pointer_cast<NemotronBoltModel>(model)) {
    if (model->p_device_kvcache_->GetType() != DeviceType::CUDA ||
        !std::dynamic_pointer_cast<DecoderOnly_Model>(model)) {
      throw std::runtime_error("device_memory_budget_bytes requires a CUDA paged decoder Engine.");
    }
    if (model->config_->model.mtp.IsEnabled() ||
        (!model->config_->model.dflash2.filename.empty() && model->config_->model.dflash2.is_dspark)) {
      throw std::runtime_error("device_memory_budget_bytes does not yet support MTP or DSpark auxiliary models.");
    }
    if (!model->device_memory_budget_initial_free_bytes_) {
      throw std::runtime_error("device_memory_budget_bytes must be configured before loading the model.");
    }
    if (!batching->device_memory_headroom_bytes) {
      throw std::runtime_error("device_memory_budget_bytes requires an explicit device_memory_headroom_bytes allowance.");
    }
    batching->num_blocks.reset();
    batching->gpu_utilization_factor = 1.0f;
  }
  EngineDependencies dependencies;
  std::optional<BackendCapabilities> declared;
  if (auto graph_model = std::dynamic_pointer_cast<Qwen4GraphModel>(model)) {
    declared = graph_model->ResolvedBackendCapabilities();
    dependencies = CreateQwen4GraphDependencies(std::move(graph_model));
  } else if (auto bolt_model = std::dynamic_pointer_cast<NemotronBoltModel>(model)) {
    dependencies = CreateNemotronBoltDependencies(std::move(bolt_model));
  } else {
    dependencies = CreateDecoderDependencies(model, preemption);
  }
  dependencies.preemption_options = preemption;
  auto capabilities = ResolveBackendCapabilities(
      *model, *dependencies.cache_manager, *dependencies.scheduler, *dependencies.model_executor,
      declared ? declared : dependencies.backend_capabilities);
  dependencies.backend_capabilities = capabilities;
  return {std::move(dependencies), capabilities};
}

}  // namespace Generators
