// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <variant>

#include <gtest/gtest.h>

#include "engine/cache_manager.h"
#include "engine/engine_invariants.h"
#include "engine/paged_key_value_cache.h"
#include "engine_test_doubles.h"
#include "engine_test_helpers.h"
#include "models/decoder_only.h"
#include "models/io/kv_cache.h"
#include "models/decoder_only_pipeline.h"
#include "models/model_state_manifest.h"
#include "models/cpu_embedding.h"
#include "models/session_options.h"
#include "models/utils.h"
#include "logging.h"
#include "dflash2_drafter.h"
#include "scoped-environment-variable.h"

namespace Generators {
namespace test {
namespace {

std::unique_ptr<PagedKeyValueCache> MakePagedCache(const std::shared_ptr<Model>& model) {
  return std::make_unique<PagedKeyValueCache>(model);
}

class PagedKeyValueCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = LoadDummyDecoderModel();
    Config::Engine::DynamicBatching dynamic_batching;
    dynamic_batching.block_size = 4;
    dynamic_batching.num_blocks = 3;
    dynamic_batching.max_batch_size = 2;
    model_->config_->engine.dynamic_batching = dynamic_batching;
    assign_target_ =
        MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_)).engine;
    cache_ = MakePagedCache(model_);
  }

  std::shared_ptr<Request> AddCommittedRequest(
      std::array<int32_t, 4> prompt) {
    auto request =
        CreateRequestWithPrompt(assign_target_, prompt);
    cache_->Add(request);
    cache_->AppendTokens(request);
    return request;
  }

  static RequestStepPlan PlanEntry(
      const std::shared_ptr<Request>& request,
      size_t target_cache_slots,
      bool newly_admitted = false,
      size_t whole_sequence_cache_slots = 0) {
    RequestStepPlan entry;
    entry.request = request;
    entry.request_id = request.get();
    entry.target_cache_slots = target_cache_slots;
    entry.whole_sequence_cache_slots = whole_sequence_cache_slots;
    entry.newly_admitted = newly_admitted;
    return entry;
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<Engine> assign_target_;
  std::unique_ptr<PagedKeyValueCache> cache_;
};

TEST_F(PagedKeyValueCacheTest, DeferredActiveRequestRunsAfterCapacityIsReleased) {
  auto first = AddCommittedRequest({2, 3, 4, 5});
  auto second = AddCommittedRequest({6, 7, 8, 9});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(first, 5));
  plan.requests.push_back(PlanEntry(second, 5));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  EXPECT_EQ(result.unserviceable_request_id, nullptr);
  ASSERT_EQ(plan.requests.size(), 1u);
  EXPECT_EQ(plan.requests[0].request, first);

  const std::array reservation_requests{
      PagedCacheReservationRequest{first.get(), 5, false},
  };
  auto reservation = cache_->Reserve(reservation_requests);
  EXPECT_TRUE(
      ValidateCacheInvariants(cache_->Snapshot(reservation)).empty());

  reservation.Commit();
  const auto snapshot = cache_->Snapshot();
  EXPECT_TRUE(ValidateCacheInvariants(snapshot).empty());
  ASSERT_EQ(snapshot.requests.size(), 2u);
  EXPECT_EQ(snapshot.requests[0].request_id, first.get());
  EXPECT_EQ(snapshot.requests[0].used_slots, 5u);
  EXPECT_EQ(snapshot.requests[0].block_ids.size(), 2u);
  EXPECT_EQ(snapshot.requests[1].request_id, second.get());
  EXPECT_EQ(snapshot.requests[1].used_slots, 4u);
  EXPECT_EQ(snapshot.requests[1].block_ids.size(), 1u);

  cache_->Remove(first);
  StepPlan next_plan;
  next_plan.requests.push_back(PlanEntry(second, 5));

  const auto next_result = cache_->PlanStepResources(next_plan);

  ASSERT_TRUE(next_result.executable);
  EXPECT_FALSE(next_result.capacity_deferred);
  EXPECT_EQ(next_result.unserviceable_request_id, nullptr);
  ASSERT_EQ(next_plan.requests.size(), 1u);
  EXPECT_EQ(next_plan.requests[0].request, second);

  const std::array next_reservation_requests{
      PagedCacheReservationRequest{second.get(), 5, false},
  };
  auto next_reservation = cache_->Reserve(next_reservation_requests);
  next_reservation.Commit();

  const auto next_snapshot = cache_->Snapshot();
  EXPECT_TRUE(ValidateCacheInvariants(next_snapshot).empty());
  ASSERT_EQ(next_snapshot.requests.size(), 1u);
  EXPECT_EQ(next_snapshot.requests[0].request_id, second.get());
  EXPECT_EQ(next_snapshot.requests[0].used_slots, 5u);
  EXPECT_EQ(next_snapshot.requests[0].block_ids.size(), 2u);
}

TEST_F(PagedKeyValueCacheTest, ReportsCommittedBoundaryForResident) {
  auto request = AddCommittedRequest({2, 3, 4, 5});

  EXPECT_EQ(cache_->CommittedSlots(request.get()), 4u);
  EXPECT_THROW(cache_->CommittedSlots(this), StepPlanningConsistencyError);
}

TEST_F(PagedKeyValueCacheTest, PrefixPublicationEligibilityTracksCommittedBlockBoundaries) {
  for (const bool checkpoint_required : {false, true}) {
    model_->config_->engine.dynamic_batching->prefix_caching = true;
    cache_ = std::make_unique<PagedKeyValueCache>(model_, 0, 0, checkpoint_required, 2);
    auto request = AddCommittedRequest({2, 3, 4, 5});
    EXPECT_FALSE(cache_->CanSealCommittedBlocks(this));
    ASSERT_TRUE(cache_->CanSealCommittedBlocks(request.get()));
    if (!checkpoint_required) {
      cache_->SealCommittedBlocks(request.get(), std::array<int32_t, 4>{2, 3, 4, 5});
      EXPECT_FALSE(cache_->CanSealCommittedBlocks(request.get()));
    }
    for (const size_t slots : {size_t{5}, size_t{8}}) {
      const std::array reservations{PagedCacheReservationRequest{request.get(), slots, false}};
      auto reservation = cache_->Reserve(reservations);
      reservation.Commit();
      EXPECT_EQ(cache_->CanSealCommittedBlocks(request.get()), slots == 8);
    }
    cache_->Remove(request);
    EXPECT_FALSE(cache_->CanSealCommittedBlocks(request.get()));
  }
}

TEST_F(PagedKeyValueCacheTest, DisabledPrefixCachingHasNoPublicationBoundary) {
  model_->config_->engine.dynamic_batching->prefix_caching = false;
  cache_ = MakePagedCache(model_);
  auto request = AddCommittedRequest({2, 3, 4, 5});
  EXPECT_FALSE(cache_->CanSealCommittedBlocks(request.get()));
}

TEST_F(PagedKeyValueCacheTest, ValidatedRemovalReleasesAndReindexesCommittedTables) {
  auto first = AddCommittedRequest({2, 3, 4, 5});
  auto second = AddCommittedRequest({6, 7, 8, 9});

  cache_->ValidateRemove(first.get());
  cache_->RemoveValidated(first.get());

  EXPECT_FALSE(cache_->OwnsRequest(first.get()));
  EXPECT_TRUE(cache_->OwnsRequest(second.get()));
  EXPECT_EQ(cache_->CommittedSlots(second.get()), 4u);
  const auto snapshot = cache_->Snapshot();
  ASSERT_EQ(snapshot.requests.size(), 1u);
  EXPECT_EQ(snapshot.requests.front().request_id, second.get());
  EXPECT_EQ(snapshot.free_blocks, 2u);
}

TEST_F(PagedKeyValueCacheTest, DeferredActiveRequestsStillConsumeAdmissionCapacity) {
  auto unserviceable = AddCommittedRequest({2, 3, 4, 5});
  auto fitting = AddCommittedRequest({6, 7, 8, 9});
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(unserviceable, 13));
  plan.requests.push_back(PlanEntry(fitting, 4));
  plan.requests.push_back(PlanEntry(pending, 1, true));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  EXPECT_EQ(result.unserviceable_request_id, unserviceable.get());
  ASSERT_EQ(plan.requests.size(), 1u);
  EXPECT_EQ(plan.requests[0].request, fitting);
  EXPECT_FALSE(plan.requests[0].newly_admitted);
}

// A chunked prefill asks for one chunk at a time, but admission has to be decided on the whole
// prompt: the pool is three blocks of four slots, so a prompt of thirteen slots can never fit even
// though its first chunk would.
TEST_F(PagedKeyValueCacheTest, PromptTooLargeForThePoolIsUnserviceableEvenWhenItsChunkFits) {
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(pending, /*target_cache_slots=*/1, /*newly_admitted=*/true,
                                    /*whole_sequence_cache_slots=*/13));

  const auto result = cache_->PlanStepResources(plan);

  EXPECT_FALSE(result.executable);
  EXPECT_EQ(result.unserviceable_request_id, pending.get());
  EXPECT_TRUE(plan.requests.empty());
}

// Admission also has to wait for enough free blocks to hold the whole prompt, so a request never
// starts a chunked prefill it cannot finish.
TEST_F(PagedKeyValueCacheTest, AdmissionWaitsUntilTheWholePromptFits) {
  auto committed = AddCommittedRequest({2, 3, 4, 5});
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(committed, /*target_cache_slots=*/4));
  // One block is already taken, leaving two of the three: the chunk needs one, the prompt needs
  // three.
  plan.requests.push_back(PlanEntry(pending, /*target_cache_slots=*/1, /*newly_admitted=*/true,
                                    /*whole_sequence_cache_slots=*/9));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  EXPECT_EQ(result.unserviceable_request_id, nullptr);
  ASSERT_EQ(plan.requests.size(), 1u);
  EXPECT_EQ(plan.requests[0].request, committed);
}

TEST_F(PagedKeyValueCacheTest, OmittedResidentKeepsItsCommittedBlockTable) {
  auto omitted = AddCommittedRequest({2, 3, 4, 5});
  auto scheduled = AddCommittedRequest({6, 7, 8, 9});
  const auto before = cache_->Snapshot();

  StepPlan plan;
  plan.requests.push_back(PlanEntry(scheduled, 5));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  ASSERT_EQ(plan.requests.size(), 1u);
  const std::array reservation_requests{
      PagedCacheReservationRequest{scheduled.get(), 5, false},
  };
  auto reservation = cache_->Reserve(reservation_requests);
  reservation.Commit();

  const auto after = cache_->Snapshot();
  ASSERT_EQ(before.requests.size(), 2u);
  ASSERT_EQ(after.requests.size(), 2u);
  EXPECT_EQ(after.requests[0].request_id, omitted.get());
  EXPECT_EQ(after.requests[0].block_ids, before.requests[0].block_ids);
  EXPECT_EQ(after.requests[0].used_slots, before.requests[0].used_slots);
  EXPECT_EQ(after.requests[1].request_id, scheduled.get());
  EXPECT_EQ(after.requests[1].used_slots, 5u);
}

TEST_F(PagedKeyValueCacheTest, OmittedResidentsStillLimitNewAdmissions) {
  auto first = AddCommittedRequest({2, 3, 4, 5});
  auto second = AddCommittedRequest({6, 7, 8, 9});
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(pending, 1, true, 1));

  const auto result = cache_->PlanStepResources(plan);

  EXPECT_FALSE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  EXPECT_EQ(result.outcome.kind, StepOutcomeKind::CapacityDeferred);
  EXPECT_TRUE(plan.requests.empty());
}

TEST_F(PagedKeyValueCacheTest, BlockedPrefillDoesNotPreventLaterAdmission) {
  auto resident = AddCommittedRequest({2, 3, 4, 5});
  auto blocked = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});
  auto fitting = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{11});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(resident, 4));
  plan.requests.push_back(PlanEntry(blocked, 1, true, 9));
  plan.requests.push_back(PlanEntry(fitting, 1, true, 4));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  ASSERT_EQ(plan.requests.size(), 2u);
  EXPECT_EQ(plan.requests[0].request, resident);
  EXPECT_EQ(plan.requests[1].request, fitting);
}

TEST_F(PagedKeyValueCacheTest, InterleavedAdmissionAndResidentSubsetAreSelectedByIdentity) {
  model_->config_->engine.dynamic_batching->max_batch_size = 3;
  cache_ = MakePagedCache(model_);

  auto omitted = AddCommittedRequest({2, 3, 4, 5});
  auto resident = AddCommittedRequest({6, 7, 8, 9});
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 1>{10});

  StepPlan plan;
  plan.requests.push_back(PlanEntry(pending, 1, true, 1));
  plan.requests.push_back(PlanEntry(resident, 4));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_FALSE(result.capacity_deferred);
  ASSERT_EQ(plan.requests.size(), 2u);
  EXPECT_EQ(plan.requests[0].request, pending);
  EXPECT_TRUE(plan.requests[0].newly_admitted);
  EXPECT_EQ(plan.requests[1].request, resident);
  EXPECT_FALSE(plan.requests[1].newly_admitted);

  const auto snapshot = cache_->Snapshot();
  ASSERT_EQ(snapshot.requests.size(), 2u);
  EXPECT_EQ(snapshot.requests[0].request_id, omitted.get());
  EXPECT_EQ(snapshot.requests[0].used_slots, 4u);
}

TEST_F(PagedKeyValueCacheTest, GlobalOnlyPrefillChunkReservesWholePrompt) {
  auto pending = CreateRequestWithPrompt(
      assign_target_, std::array<int32_t, 9>{2, 3, 4, 5, 6, 7, 8, 9, 10});

  StepPlan plan;
  plan.requests.push_back(
      PlanEntry(pending, /*target_cache_slots=*/3,
                /*newly_admitted=*/true,
                /*whole_sequence_cache_slots=*/9));

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  const std::array reservation_requests{
      PagedCacheReservationRequest{pending.get(), 3, true, 9},
  };
  auto reservation = cache_->Reserve(reservation_requests);
  EXPECT_EQ(reservation.ReservedBlockCount(), 3u);
}

TEST_F(PagedKeyValueCacheTest, SharedReclaimablePrefixIsChargedOnceAcrossAdmissions) {
  model_->config_->engine.dynamic_batching->num_blocks = 3;
  model_->config_->engine.dynamic_batching->max_batch_size = 3;
  model_->config_->engine.dynamic_batching->prefix_caching = true;
  cache_ = MakePagedCache(model_);

  const std::array<int32_t, 4> prefix{2, 3, 4, 5};
  auto source = AddCommittedRequest(prefix);
  cache_->SealCommittedBlocks(source.get(), prefix);
  cache_->Remove(source);
  const auto retained = cache_->Snapshot();
  ASSERT_EQ(retained.free_blocks, 2u);
  ASSERT_EQ(retained.blocks.size(), 1u);
  EXPECT_EQ(retained.blocks.front().ref_count, 1u);

  const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};
  StepPlan plan;
  std::array<std::shared_ptr<Request>, 3> pending;
  for (size_t index = 0; index < pending.size(); ++index) {
    pending[index] = CreateRequestWithPrompt(assign_target_, prompt);
    auto entry = PlanEntry(pending[index], /*target_cache_slots=*/5,
                           /*newly_admitted=*/true,
                           /*whole_sequence_cache_slots=*/5);
    auto match = cache_->MatchPrefix(prompt, prompt.size() - 1);
    ASSERT_EQ(match.token_count, prefix.size());
    entry.prefix_match =
        std::make_shared<const PrefixCacheMatch>(std::move(match));
    plan.requests.push_back(std::move(entry));
  }

  const auto result = cache_->PlanStepResources(plan);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  ASSERT_EQ(plan.requests.size(), 2u);
  EXPECT_EQ(plan.requests[0].request, pending[0]);
  EXPECT_EQ(plan.requests[1].request, pending[1]);
  EXPECT_TRUE(ValidateCacheInvariants(cache_->Snapshot()).empty());
}

TEST_F(PagedKeyValueCacheTest, PlannedReleaseChargesSharedPrefixOnceAcrossAdmissions) {
  model_->config_->engine.dynamic_batching->max_batch_size = 3;
  model_->config_->engine.dynamic_batching->prefix_caching = true;
  cache_ = MakePagedCache(model_);

  const std::array<int32_t, 4> prefix{2, 3, 4, 5};
  auto source = AddCommittedRequest(prefix);
  cache_->SealCommittedBlocks(source.get(), prefix);
  const auto before = cache_->Snapshot();
  ASSERT_EQ(before.free_blocks, 2u);
  ASSERT_EQ(before.blocks.size(), 1u);
  ASSERT_EQ(before.blocks.front().ref_count, 2u);

  const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};
  StepPlan plan;
  std::array<std::shared_ptr<Request>, 3> pending;
  for (size_t index = 0; index < pending.size(); ++index) {
    pending[index] = CreateRequestWithPrompt(assign_target_, prompt);
    auto entry = PlanEntry(pending[index], /*target_cache_slots=*/5,
                           /*newly_admitted=*/true,
                           /*whole_sequence_cache_slots=*/5);
    auto match = cache_->MatchPrefix(prompt, prompt.size() - 1);
    ASSERT_EQ(match.token_count, prefix.size());
    entry.prefix_match =
        std::make_shared<const PrefixCacheMatch>(std::move(match));
    plan.requests.push_back(std::move(entry));
  }
  auto after_release_plan = plan;
  const std::array<const void*, 1> released_requests{source.get()};

  const auto result = cache_->PlanStepResources(plan, released_requests);

  ASSERT_TRUE(result.executable);
  EXPECT_TRUE(result.capacity_deferred);
  ASSERT_EQ(plan.requests.size(), 2u);
  EXPECT_EQ(plan.requests[0].request, pending[0]);
  EXPECT_EQ(plan.requests[1].request, pending[1]);
  EXPECT_TRUE(cache_->OwnsRequest(source.get()));
  EXPECT_EQ(cache_->Snapshot().free_blocks, before.free_blocks);
  EXPECT_EQ(cache_->Snapshot().blocks.front().ref_count, 2u);

  cache_->Remove(source);
  const auto after_release_result = cache_->PlanStepResources(after_release_plan);
  EXPECT_EQ(after_release_result.executable, result.executable);
  EXPECT_EQ(after_release_result.capacity_deferred, result.capacity_deferred);
  ASSERT_EQ(after_release_plan.requests.size(), plan.requests.size());
  for (size_t index = 0; index < plan.requests.size(); ++index) {
    EXPECT_EQ(after_release_plan.requests[index].request, plan.requests[index].request);
  }

  const std::array reservation_requests{
      PagedCacheReservationRequest{pending[0].get(), 5, true, 5,
                                   plan.requests[0].prefix_match.get()},
      PagedCacheReservationRequest{pending[1].get(), 5, true, 5,
                                   plan.requests[1].prefix_match.get()},
  };
  auto reservation = cache_->Reserve(reservation_requests);
  reservation.Commit();
  const auto after = cache_->Snapshot();
  EXPECT_EQ(after.free_blocks, 0u);
  EXPECT_EQ(after.requests.size(), 2u);
  EXPECT_TRUE(ValidateCacheInvariants(after).empty());
}

TEST(PagedKeyValueCacheManifestTest, AllocatesOnlySparseLogicalLayersUsingDecoderBindings) {
  auto model = LoadSyntheticPagedModel();
  ASSERT_TRUE(model->config_->model.decoder.state_groups.has_value());
  ASSERT_EQ(model->config_->model.decoder.state_groups->size(), 1u);
  EXPECT_EQ(model->config_->model.decoder.state_groups->front().layer_ids,
            std::vector<int>({1, 4}));

  auto cache = MakePagedCache(model);

  const auto values = cache->Cache();
  const auto input_names = cache->Names();
  const auto output_names = cache->OutputNames();

  ASSERT_EQ(values.size(), 2u);
  ASSERT_EQ(input_names.size(), 2u);
  ASSERT_EQ(output_names.size(), 2u);
  EXPECT_STREQ(input_names[0].first, "past_key_values.1.key");
  EXPECT_STREQ(input_names[0].second, "past_key_values.1.value");
  EXPECT_STREQ(output_names[0].first, "present.1.key");
  EXPECT_STREQ(output_names[0].second, "present.1.value");
  EXPECT_STREQ(input_names[1].first, "past_key_values.4.key");
  EXPECT_STREQ(input_names[1].second, "past_key_values.4.value");
  EXPECT_STREQ(output_names[1].first, "present.4.key");
  EXPECT_STREQ(output_names[1].second, "present.4.value");
  EXPECT_EQ(
      values[0].first->GetTensorTypeAndShapeInfo()->GetElementType(),
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
}

TEST(PagedKeyValueCacheManifestTest, DenseLegacyManifestRetainsSequentialBindings) {
  auto model = LoadDummyDecoderModel();
  model->config_->engine.dynamic_batching = Config::Engine::DynamicBatching{};
  model->config_->engine.dynamic_batching->block_size = 4;
  model->config_->engine.dynamic_batching->num_blocks = 3;
  ASSERT_FALSE(model->config_->model.decoder.state_groups.has_value());

  auto cache = MakePagedCache(model);
  const auto input_names = cache->Names();
  const auto output_names = cache->OutputNames();

  ASSERT_EQ(input_names.size(), 1u);
  ASSERT_EQ(output_names.size(), 1u);
  EXPECT_STREQ(input_names[0].first, "past_key_values.0.key");
  EXPECT_STREQ(input_names[0].second, "past_key_values.0.value");
  EXPECT_STREQ(output_names[0].first, "present.0.key");
  EXPECT_STREQ(output_names[0].second, "present.0.value");
  EXPECT_EQ(
      cache->Cache()[0].first->GetTensorTypeAndShapeInfo()->GetElementType(),
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
}

TEST(PagedKeyValueCacheManifestTest, CacheManagerConstructsFromSparseManifest) {
  auto manager = CacheManager::Create(LoadSyntheticPagedModel());

  EXPECT_TRUE(manager->SupportsDynamicBatching());
  EXPECT_EQ(manager->Snapshot().total_blocks, 128u);
}

TEST(PagedKeyValueCacheManifestTest, AllocationUsesPhysicalHeadWidth) {
  auto model = LoadSyntheticPagedModel();
  model->config_->model.decoder.head_size = 2;
  auto cache = MakePagedCache(model);
  EXPECT_EQ(PagedKeyValueCacheBytesPerBlock(model), 64u);
  for (const auto& values : cache->Cache()) {
    EXPECT_EQ(values.first->GetTensorTypeAndShapeInfo()->GetShape().back(), 1);
    EXPECT_EQ(values.second->GetTensorTypeAndShapeInfo()->GetShape().back(), 1);
  }
}

TEST(CpuEmbeddingTest, ActualFreeMemoryMustHaveThreeGiBHeadroom) {
  constexpr size_t gib = size_t{1} << 30;
  EXPECT_FALSE(HasGpuEmbeddingHeadroom(0));
  EXPECT_FALSE(HasGpuEmbeddingHeadroom(3 * gib - 1));
  EXPECT_TRUE(HasGpuEmbeddingHeadroom(3 * gib));
  EXPECT_TRUE(HasGpuEmbeddingHeadroom(3 * gib + 1));
  EXPECT_FALSE(HasGpuEmbeddingHeadroom(8 * gib, /*device_budgeted=*/true));
}

#if USE_CUDA
// Serializes a minimal ONNX graph `embeds = Gather(table, input_ids)` with a float [vocab, hidden] table.
std::string EmbeddingGatherGraph(const std::vector<float>& table, int64_t vocab, int64_t hidden) {
  const auto varint = [](uint64_t value) {
    std::string out;
    while (value >= 0x80u) {
      out.push_back(static_cast<char>((value & 0x7fu) | 0x80u));
      value >>= 7;
    }
    out.push_back(static_cast<char>(value));
    return out;
  };
  const auto number = [&](uint32_t field, uint64_t value) { return varint(uint64_t{field} << 3) + varint(value); };
  const auto bytes = [&](uint32_t field, std::string_view value) {
    return varint((uint64_t{field} << 3) | 2u) + varint(value.size()) + std::string{value};
  };
  const auto value_info = [&](std::string_view name, uint64_t elem_type, bool with_hidden) {
    std::string shape = bytes(1, bytes(2, "num_tokens"));
    if (with_hidden) shape += bytes(1, number(1, static_cast<uint64_t>(hidden)));
    return bytes(1, name) + bytes(2, bytes(1, number(1, elem_type) + bytes(2, shape)));
  };
  const std::string raw(reinterpret_cast<const char*>(table.data()), table.size() * sizeof(float));
  const std::string initializer = number(1, static_cast<uint64_t>(vocab)) + number(1, static_cast<uint64_t>(hidden)) +
                                  number(2, 1) + bytes(8, "table") + bytes(9, raw);
  const std::string node = bytes(1, "table") + bytes(1, "input_ids") + bytes(2, "embeds") + bytes(4, "Gather");
  const std::string graph = bytes(1, node) + bytes(2, "embedding") + bytes(5, initializer) +
                            bytes(11, value_info("input_ids", 7, false)) + bytes(12, value_info("embeds", 1, true));
  return number(1, 8) + bytes(8, number(2, 17)) + bytes(7, graph);
}

class ScopedGpuEmbeddingOverride {
 public:
  ScopedGpuEmbeddingOverride() {
    if (const char* value = std::getenv("ORTGENAI_GPU_EMBEDDING")) previous_ = value;
  }
  ~ScopedGpuEmbeddingOverride() { Set(previous_ ? previous_->c_str() : ""); }
  static void Set(const char* value) {
#ifdef _WIN32
    _putenv_s("ORTGENAI_GPU_EMBEDDING", value);
#else
    setenv("ORTGENAI_GPU_EMBEDDING", value, 1);
#endif
  }

 private:
  std::optional<std::string> previous_;
};

TEST(CpuEmbeddingTest, DeferredPromotionKeepsTheInMemoryGraphInsteadOfReloadingThePackageFile) {
  std::shared_ptr<Model> model;
  try {
    model = LoadSyntheticPagedCudaModel();
  } catch (const std::exception& error) {
    GTEST_SKIP() << "CUDA EP unavailable: " << error.what();
  }
  constexpr int64_t vocab = 8;
  constexpr int64_t hidden = 2;
  std::vector<float> disk_table(vocab * hidden);
  std::vector<float> memory_table(vocab * hidden);
  for (int64_t i = 0; i < vocab * hidden; ++i) {
    disk_table[i] = 100.0f + static_cast<float>(i);
    memory_table[i] = static_cast<float>(i);
  }
  const auto dir = std::filesystem::temp_directory_path() / "ortgenai_embedding_promotion";
  std::filesystem::create_directories(dir);
  {
    std::ofstream out(dir / "embedding.onnx", std::ios::binary);
    out << EmbeddingGatherGraph(disk_table, vocab, hidden);
  }
  const std::string memory_graph = EmbeddingGatherGraph(memory_table, vocab, hidden);

  auto& config = *model->config_;
  config.config_path = fs::path{dir.string()};
  config.model.decoder.hidden_size = static_cast<int>(hidden);
  config.model.embedding.filename = "embedding.onnx";
  config.model.embedding.inputs.input_ids = "input_ids";
  config.model.embedding.outputs.embeddings = "embeds";
  config.model.embedding.prefault = false;
  config.model_data_spans_["embedding.onnx"] =
      std::span<const std::byte>{reinterpret_cast<const std::byte*>(memory_graph.data()), memory_graph.size()};

  ScopedGpuEmbeddingOverride restore_override;
  ScopedGpuEmbeddingOverride::Set("0");
  CpuEmbedding embedding{*model, GetOrtEnv()};
  // Promotion is requested after construction, when caller-owned graph bytes may be gone.
  ScopedGpuEmbeddingOverride::Set("1");
  embedding.InitializeGpuPlacement(*model, GetOrtEnv());

  Tensor output{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> shape{3, hidden};
  output.CreateTensor(shape);
  CpuEmbedding::Workspace workspace;
  const std::array<int64_t, 3> ids{1, 4, 7};
  embedding.Run(ids, output, workspace);
  const float* values = output.GetData<float>();
  EXPECT_EQ(std::vector<float>(values, values + 3 * hidden), (std::vector<float>{2, 3, 8, 9, 14, 15}));

  config.model_data_spans_.erase("embedding.onnx");
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
}
#endif

TEST_F(PagedKeyValueCacheTest, HostPayloadViewsBucketBothSidesAndAliasTheBacking) {
  constexpr int64_t capacity = 10;
  const std::array<int64_t, 4> key_shape{capacity, 4, 2, 3};
  const std::array<int64_t, 4> value_shape{capacity, 4, 2, 2};
  auto& allocator = model_->allocator_cpu_;
  auto key = OrtValue::CreateTensor(allocator, key_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto value = OrtValue::CreateTensor(allocator, value_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const std::array full{std::pair{key.get(), value.get()}};
  const std::array<int64_t, 2> table_shape{2, 2};
  auto table = OrtValue::CreateTensor(allocator, table_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  PagedHostPayloadViews views;
  const auto bind = [&](int32_t highest, int64_t expected) {
    const std::array<int32_t, 4> ids{0, -1, highest, -1};
    std::copy(ids.begin(), ids.end(), table->GetTensorMutableData<int32_t>());
    auto bound = full;
    views.Bind(bound, *table, capacity);
    auto [k, v] = bound[0];
    EXPECT_EQ(k->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{expected, 4, 2, 3}));
    EXPECT_EQ(v->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{expected, 4, 2, 2}));
    EXPECT_EQ(k->GetTensorRawData(), key->GetTensorRawData());
    EXPECT_EQ(v->GetTensorRawData(), value->GetTensorRawData());
    if (expected == capacity) EXPECT_EQ(bound, full);
    return bound[0];
  };
  const auto small = bind(2, 4);
  small.first->GetTensorMutableData<float>()[2 * 24] = 37.0f;
  small.second->GetTensorMutableData<float>()[2 * 16] = 23.0f;
  EXPECT_EQ(bind(3, 4), small);
  EXPECT_EQ(bind(10, 10), full[0]);  // Out-of-capacity IDs must never use a stale view.
  EXPECT_EQ(bind(2, 4), small);
  const auto grown = bind(5, 8);
  EXPECT_EQ(grown.first->GetTensorData<float>()[2 * 24], 37.0f);
  EXPECT_EQ(grown.second->GetTensorData<float>()[2 * 16], 23.0f);
  EXPECT_EQ(bind(8, 10), full[0]);  // A partial final bucket binds the full cache.
  EXPECT_EQ(bind(2, 4).first->GetTensorData<float>()[2 * 24], 37.0f);
}

TEST(PagedKeyValueCacheManifestTest, HostPayloadOptInKeepsFullCacheOnCpu) {
  ScopedEnvironmentVariable setting{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "1"};
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  config->model.decoder.filename = "decoder-per-token.onnx";
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.num_blocks = 16;
  batching.prefix_caching = false;
  const auto engine = MakeDoublesEngine(model, /*capacity=*/2, EosToken(*model)).engine;
  auto cache = MakePagedCache(model);
  const std::array<int32_t, 4> prompt{2, 3, 4, 5};
  auto first = CreateRequestWithPrompt(engine, prompt);
  auto second = CreateRequestWithPrompt(engine, prompt);
  for (const auto& request : {first, second}) {
    cache->Add(request);
    cache->AppendTokens(request);
  }
  cache->Remove(first);
  auto params = CreateGeneratorParams(*model);
  ModelIO state(*params, *model);
  auto* backing = cache->Cache()[0].first;
  ASSERT_EQ(backing->GetTensorTypeAndShapeInfo()->GetShape()[0], 16);

  cache->UpdateState(state, {second});
  ASSERT_EQ(state.inputs_[0], backing);
  EXPECT_EQ(state.inputs_[0], state.outputs_[0]);
  EXPECT_EQ(state.inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[0], 16);
  EXPECT_EQ(state.inputs_.back()->GetTensorData<int32_t>()[0], 1);
  EXPECT_EQ(state.outputs_[0]->GetTensorRawData(), backing->GetTensorRawData());
  state.outputs_[0]->GetTensorMutableData<float>()[4] = 37.0f;

  {
    const std::array requests{PagedCacheReservationRequest{second.get(), 9, false}};
    auto reservation = cache->Reserve(requests);
    cache->UpdateState(state, {second}, reservation, 4);
    EXPECT_EQ(state.inputs_[0], state.outputs_[0]);
    EXPECT_EQ(state.inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[0], 16);
    EXPECT_EQ(state.inputs_[0]->GetTensorData<float>()[4], 37.0f);
    EXPECT_EQ(state.inputs_.back()->GetTensorData<int32_t>()[3], -1);
  }
  cache->UpdateState(state, {second});
  EXPECT_EQ(state.inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[0], 16);
  EXPECT_EQ(state.inputs_[0]->GetTensorData<float>()[4], 37.0f);
  EXPECT_EQ(backing->GetTensorTypeAndShapeInfo()->GetShape()[0], 16);
}

TEST(PagedKeyValueCacheManifestTest, HostPayloadOptInKeepsFullFixedAxisCpuCache) {
  ScopedEnvironmentVariable setting{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "1"};
  auto model = LoadSyntheticCompositeModel();
  model->config_->engine.dynamic_batching->prefix_caching = false;
  auto cache = MakePagedCache(model);
  auto params = CreateGeneratorParams(*model);
  ModelIO state(*params, *model);
  cache->UpdateState(state, {});
  EXPECT_EQ(state.inputs_[0], cache->Cache()[0].first);
  EXPECT_EQ(state.outputs_[0], state.inputs_[0]);
}

TEST_F(PagedKeyValueCacheTest, HostPayloadViewsSupportTight32AndExactModes) {
  constexpr int64_t capacity = 120;
  const std::array<int64_t, 4> shape{capacity, 2, 1, 2};
  auto& allocator = model_->allocator_cpu_;
  auto key = OrtValue::CreateTensor(allocator, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  auto value = OrtValue::CreateTensor(allocator, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  const std::array full{std::pair{key.get(), value.get()}};
  const std::array<int64_t, 2> table_shape{1, 2};
  auto table = OrtValue::CreateTensor(allocator, table_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);

  PagedHostPayloadViews tight_views;
  const auto bind_mode = [&](PagedHostPayloadViews& views, PagedHostViewMode mode, int32_t highest, int64_t expected) {
    const std::array<int32_t, 2> ids{0, highest};
    std::copy(ids.begin(), ids.end(), table->GetTensorMutableData<int32_t>());
    auto bound = full;
    views.Bind(bound, *table, static_cast<size_t>(capacity), mode);
    EXPECT_EQ(bound[0].first->GetTensorTypeAndShapeInfo()->GetShape()[0], expected);
    EXPECT_EQ(bound[0].second->GetTensorTypeAndShapeInfo()->GetShape()[0], expected);
    EXPECT_EQ(bound[0].first->GetTensorData<float>(), key->GetTensorData<float>());
    if (expected == capacity) {
      EXPECT_EQ(bound[0].first, key.get());
    }
  };

  // Tight32 uses power-of-two up to 32 blocks, then 32-block steps clamped to capacity.
  bind_mode(tight_views, PagedHostViewMode::Tight32, 4, 8);
  bind_mode(tight_views, PagedHostViewMode::Tight32, 31, 32);
  bind_mode(tight_views, PagedHostViewMode::Tight32, 32, 64);
  bind_mode(tight_views, PagedHostViewMode::Tight32, 64, 96);
  bind_mode(tight_views, PagedHostViewMode::Tight32, 96, 120);

  // Exact exposes the exact highest referenced block count without rounding.
  PagedHostPayloadViews exact_views;
  bind_mode(exact_views, PagedHostViewMode::Exact, 4, 5);
  bind_mode(exact_views, PagedHostViewMode::Exact, 64, 65);
  bind_mode(exact_views, PagedHostViewMode::Exact, 119, 120);
}

std::string EncodeTestProtoVarint(uint64_t value) {
  std::string out;
  do {
    uint8_t byte = static_cast<uint8_t>(value & 0x7fu);
    value >>= 7;
    if (value != 0) byte |= 0x80u;
    out.push_back(static_cast<char>(byte));
  } while (value != 0);
  return out;
}

std::string EncodeTestProtoVarintField(uint32_t field, uint64_t value) {
  return EncodeTestProtoVarint(uint64_t{field} << 3) + EncodeTestProtoVarint(value);
}

std::string EncodeTestProtoBytesField(uint32_t field, const std::string& payload) {
  return EncodeTestProtoVarint((uint64_t{field} << 3) | 2u) +
         EncodeTestProtoVarint(payload.size()) + payload;
}

std::string EncodeTestTensorValueInfo(const std::string& name, int32_t elem_type,
                                      const std::vector<std::variant<int64_t, std::string>>& dims) {
  std::string shape;
  for (const auto& dim : dims) {
    std::string dim_proto;
    if (const auto* value = std::get_if<int64_t>(&dim)) {
      dim_proto = EncodeTestProtoVarintField(1, static_cast<uint64_t>(*value));
    } else {
      dim_proto = EncodeTestProtoBytesField(2, std::get<std::string>(dim));
    }
    shape += EncodeTestProtoBytesField(1, dim_proto);
  }
  const std::string tensor_type = EncodeTestProtoVarintField(1, static_cast<uint64_t>(elem_type)) +
                                  EncodeTestProtoBytesField(2, shape);
  return EncodeTestProtoBytesField(1, name) +
         EncodeTestProtoBytesField(2, EncodeTestProtoBytesField(1, tensor_type));
}

std::string EncodeTestIntAttr(const std::string& name, int64_t value) {
  return EncodeTestProtoBytesField(1, name) +
         EncodeTestProtoVarintField(3, static_cast<uint64_t>(value)) +
         EncodeTestProtoVarintField(20, 2);
}

std::string BuildTestFp16Bytes(int64_t rows, int64_t cols, float scale, float bias) {
  std::string raw(static_cast<size_t>(rows * cols) * sizeof(uint16_t), '\0');
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      const float v = bias + scale * static_cast<float>((r + 1) * (c + 1) - 3 * c);
      const uint16_t bits = FastFloat32ToFloat16(v);
      std::memcpy(raw.data() + static_cast<size_t>(r * cols + c) * sizeof(uint16_t), &bits,
                  sizeof(uint16_t));
    }
  }
  return raw;
}

std::string EncodeTestFp16Initializer(const std::string& name, int64_t rows, int64_t cols,
                                      float scale, float bias) {
  const std::string raw = BuildTestFp16Bytes(rows, cols, scale, bias);
  return EncodeTestProtoVarintField(1, static_cast<uint64_t>(rows)) +
         EncodeTestProtoVarintField(1, static_cast<uint64_t>(cols)) +
         EncodeTestProtoVarintField(2, 10) +  // ONNX FLOAT16
         EncodeTestProtoBytesField(8, name) +
         EncodeTestProtoBytesField(9, raw);
}

std::string EncodeTestExternalFp16Initializer(const std::string& name, int64_t rows, int64_t cols,
                                              const std::string& location, size_t offset,
                                              size_t length) {
  const auto kv = [](const std::string& key, const std::string& value) {
    return EncodeTestProtoBytesField(13, EncodeTestProtoBytesField(1, key) +
                                             EncodeTestProtoBytesField(2, value));
  };
  return EncodeTestProtoVarintField(1, static_cast<uint64_t>(rows)) +
         EncodeTestProtoVarintField(1, static_cast<uint64_t>(cols)) +
         EncodeTestProtoVarintField(2, 10) +  // ONNX FLOAT16
         EncodeTestProtoBytesField(8, name) +
         kv("location", location) +
         kv("offset", std::to_string(offset)) +
         kv("length", std::to_string(length)) +
         EncodeTestProtoVarintField(14, 1);  // TensorProto::EXTERNAL
}

struct IsolatedMlxModelArtifacts {
  std::string onnx_bytes;
  std::string external_data_bytes;
};

IsolatedMlxModelArtifacts BuildIsolatedMlxPagedAttentionModelBytes() {
  constexpr int32_t kInt32 = 6;
  constexpr int32_t kInt64 = 7;
  constexpr int32_t kFloat16 = 10;
  constexpr int64_t kVocabSize = 8;
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kKvHeads = 1;
  constexpr int64_t kHeadSize = 8;
  constexpr size_t kExternalPrefixBytes = 64;

  const auto make_gather = [](const std::string& node_name, const std::string& table,
                              const std::string& out) {
    return EncodeTestProtoBytesField(1, table) +
           EncodeTestProtoBytesField(1, "input_ids") +
           EncodeTestProtoBytesField(2, out) +
           EncodeTestProtoBytesField(3, node_name) +
           EncodeTestProtoBytesField(4, "Gather") +
           EncodeTestProtoBytesField(5, EncodeTestIntAttr("axis", 0));
  };

  std::string paged_attn;
  for (const char* input : {"q", "k", "v", "past_key_values.0.key", "past_key_values.0.value",
                            "cumulative_sequence_lengths", "past_sequence_lengths",
                            "block_table"}) {
    paged_attn += EncodeTestProtoBytesField(1, input);
  }
  for (const char* output : {"logits", "present.0.key", "present.0.value"}) {
    paged_attn += EncodeTestProtoBytesField(2, output);
  }
  paged_attn += EncodeTestProtoBytesField(3, "paged_attention_0");
  paged_attn += EncodeTestProtoBytesField(4, "PagedAttention");
  paged_attn += EncodeTestProtoBytesField(5, EncodeTestIntAttr("num_heads", 1));
  paged_attn += EncodeTestProtoBytesField(5, EncodeTestIntAttr("kv_num_heads", kKvHeads));
  paged_attn += EncodeTestProtoBytesField(5, EncodeTestIntAttr("is_causal", 1));
  paged_attn += EncodeTestProtoBytesField(7, "com.microsoft");

  // Store embed_q in an external weights file at a non-zero offset so loading the certified
  // in-memory ModelProto bytes exercises external initializer path resolution.
  const std::string embed_q_raw = BuildTestFp16Bytes(kVocabSize, kHeadSize, 0.03f, 0.15f);
  std::string external_data(kExternalPrefixBytes, '\x5A');
  external_data += embed_q_raw;

  std::string graph;
  graph += EncodeTestProtoBytesField(1, make_gather("gather_q", "embed_q", "q"));
  graph += EncodeTestProtoBytesField(1, make_gather("gather_k", "embed_k", "k"));
  graph += EncodeTestProtoBytesField(1, make_gather("gather_v", "embed_v", "v"));
  graph += EncodeTestProtoBytesField(1, paged_attn);
  graph += EncodeTestProtoBytesField(2, "mlx_isolated_paged_attention");
  graph += EncodeTestProtoBytesField(
      5, EncodeTestExternalFp16Initializer("embed_q", kVocabSize, kHeadSize,
                                           "decoder.onnx.data", kExternalPrefixBytes,
                                           embed_q_raw.size()));
  graph += EncodeTestProtoBytesField(
      5, EncodeTestFp16Initializer("embed_k", kVocabSize, kHeadSize, 0.025f, -0.10f));
  graph += EncodeTestProtoBytesField(
      5, EncodeTestFp16Initializer("embed_v", kVocabSize, kHeadSize, 0.04f, 0.05f));

  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("input_ids", kInt64, {std::string{"num_tokens"}}));
  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("cumulative_sequence_lengths", kInt32,
                                    {std::string{"batch_plus_1"}}));
  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("past_sequence_lengths", kInt32, {std::string{"batch"}}));
  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("block_table", kInt32,
                                    {std::string{"batch"}, std::string{"max_blocks"}}));
  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("past_key_values.0.key", kFloat16,
                                    {std::string{"num_blocks"}, kBlockSize, kKvHeads, kHeadSize}));
  graph += EncodeTestProtoBytesField(
      11, EncodeTestTensorValueInfo("past_key_values.0.value", kFloat16,
                                    {std::string{"num_blocks"}, kBlockSize, kKvHeads, kHeadSize}));

  graph += EncodeTestProtoBytesField(
      12, EncodeTestTensorValueInfo("logits", kFloat16, {std::string{"num_tokens"}, kHeadSize}));
  graph += EncodeTestProtoBytesField(
      12, EncodeTestTensorValueInfo("present.0.key", kFloat16,
                                    {std::string{"num_blocks"}, kBlockSize, kKvHeads, kHeadSize}));
  graph += EncodeTestProtoBytesField(
      12, EncodeTestTensorValueInfo("present.0.value", kFloat16,
                                    {std::string{"num_blocks"}, kBlockSize, kKvHeads, kHeadSize}));

  const std::string onnx_opset =
      EncodeTestProtoBytesField(1, "") + EncodeTestProtoVarintField(2, 21);
  const std::string ms_opset =
      EncodeTestProtoBytesField(1, "com.microsoft") + EncodeTestProtoVarintField(2, 1);
  std::string onnx_bytes = EncodeTestProtoVarintField(1, 9) +
                           EncodeTestProtoBytesField(7, graph) +
                           EncodeTestProtoBytesField(8, onnx_opset) +
                           EncodeTestProtoBytesField(8, ms_opset);
  return {std::move(onnx_bytes), std::move(external_data)};
}

struct ScopedTempModelDir {
  std::filesystem::path path;
  explicit ScopedTempModelDir(std::filesystem::path dir) : path(std::move(dir)) {}
  ~ScopedTempModelDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

TEST(PagedKeyValueCacheManifestTest, PagedHostViewConfigAndFallbackReasonsAreValidatedEagerly) {
  {
    ScopedEnvironmentVariable views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "0"};
    ScopedEnvironmentVariable tight{"ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS", "invalid"};
    EXPECT_THROW(ReadPagedHostViewConfigFromEnv(), std::invalid_argument);
  }
  {
    ScopedEnvironmentVariable views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "0"};
    ScopedEnvironmentVariable exact{"ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS", "2"};
    EXPECT_THROW(ReadPagedHostViewConfigFromEnv(), std::invalid_argument);
  }
  {
    ScopedEnvironmentVariable views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "0"};
    ScopedEnvironmentVariable tight{"ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS", "1"};
    ScopedEnvironmentVariable exact{"ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS", "1"};
    EXPECT_THROW(ReadPagedHostViewConfigFromEnv(), std::invalid_argument);
  }
  {
    ScopedEnvironmentVariable views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "1"};
    ScopedEnvironmentVariable tight{"ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS", "1"};
    ScopedEnvironmentVariable exact{"ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS", "0"};
    const auto cfg = ReadPagedHostViewConfigFromEnv();
    EXPECT_TRUE(cfg.enabled);
    EXPECT_EQ(cfg.mode, PagedHostViewMode::Tight32);
  }
  {
    ScopedEnvironmentVariable views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", "1"};
    ScopedEnvironmentVariable tight{"ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS", "0"};
    ScopedEnvironmentVariable exact{"ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS", "1"};
    const auto cfg = ReadPagedHostViewConfigFromEnv();
    EXPECT_TRUE(cfg.enabled);
    EXPECT_EQ(cfg.mode, PagedHostViewMode::Exact);
  }
  {
    std::string reason;
    EXPECT_TRUE(ReadPagedCacheGraphFile("/nonexistent/ortgenai_missing_graph.onnx", &reason).empty());
    EXPECT_FALSE(reason.empty());
  }
  {
    std::string reason;
    const std::vector<std::pair<std::string, std::string>> keys{{"past_k", "present_k"}};
    const std::vector<std::pair<std::string, std::string>> values{{"past_v", "present_v"}};
    EXPECT_FALSE(HasIsolatedPagedCacheBindings("", "block_table", keys, values, &reason));
    EXPECT_FALSE(reason.empty());
  }
}

// Exercises the real MLX certification path (Model::CreateSession -> ReadPagedHostViewGraph ->
// HasCertifiedPagedHostViews() == true) including external weight resolution from certified
// in-memory graph bytes, PagedKeyValueCache::UpdateState reduced aliased KV bindings, and
// numerical equivalence against the full-cache baseline across bucket growth and shrinkage on
// MLXExecutionProvider.
TEST(PagedKeyValueCacheManifestTest,
     MlxCertifiedHostViewsReduceAliasedBindingsAndMatchFullCacheAcrossBucketResize) {
  if (FindRegisteredEpDevices("MLXExecutionProvider").empty()) {
    GTEST_SKIP() << "MLXExecutionProvider is not registered (pass --ep_dir containing "
                    "libonnxruntime_mlx_ep.dylib).";
  }

  constexpr int64_t kCapacity = 16;
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kHeadSize = 8;

  const auto temp_root = std::filesystem::temp_directory_path() /
                         ("ortgenai_mlx_paged_host_views_" + std::to_string(std::random_device{}()));
  std::filesystem::create_directories(temp_root);
  ScopedTempModelDir cleanup{temp_root};

  {
    const auto artifacts = BuildIsolatedMlxPagedAttentionModelBytes();
    std::ofstream onnx_out(temp_root / "decoder.onnx", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(onnx_out.is_open());
    onnx_out.write(artifacts.onnx_bytes.data(),
                   static_cast<std::streamsize>(artifacts.onnx_bytes.size()));
    ASSERT_TRUE(onnx_out.good());

    std::ofstream data_out(temp_root / "decoder.onnx.data", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(data_out.is_open());
    data_out.write(artifacts.external_data_bytes.data(),
                   static_cast<std::streamsize>(artifacts.external_data_bytes.size()));
    ASSERT_TRUE(data_out.good());
  }
  {
    std::ofstream cfg_out(temp_root / "genai_config.json", std::ios::trunc);
    ASSERT_TRUE(cfg_out.is_open());
    cfg_out << R"({
  "model": {
    "type": "decoder",
    "bos_token_id": 0,
    "eos_token_id": 0,
    "pad_token_id": 0,
    "vocab_size": 8,
    "context_length": 64,
    "decoder": {
      "session_options": {
        "log_id": "onnxruntime-genai",
        "session.disable_cpu_ep_fallback": "1",
        "provider_options": [
          {
            "MLXExecutionProvider": {}
          }
        ]
      },
      "filename": "decoder.onnx",
      "num_attention_heads": 1,
      "num_key_value_heads": 1,
      "head_size": 8,
      "hidden_size": 8,
      "num_hidden_layers": 1,
      "inputs": {
        "input_ids": "input_ids",
        "block_table": "block_table",
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      }
    }
  },
  "search": {
    "max_length": 64,
    "do_sample": false
  },
  "engine": {
    "dynamic_batching": {
      "block_size": 4,
      "num_blocks": 16,
      "max_batch_size": 4,
      "prefix_caching": false
    }
  }
})";
    ASSERT_TRUE(cfg_out.good());
  }

  ScopedEnvironmentVariable load_config_from_model{"ORT_LOAD_CONFIG_FROM_MODEL", "0"};

  struct MlxFixture {
    std::shared_ptr<Model> model;
    DecoderOnly_Model* decoder{};
    std::shared_ptr<Engine> owner;
    std::unique_ptr<PagedKeyValueCache> cache;
    std::shared_ptr<GeneratorParams> params;
    std::unique_ptr<ModelIO> state;
  };

  const auto make_fixture = [&](const char* opt_in_value, bool expect_certified) {
    ScopedEnvironmentVariable host_views{"ORTGENAI_MLX_PAGED_HOST_VIEWS", opt_in_value};
    auto config = CreateConfig(GetOrtEnv(), temp_root.string().c_str());
    MlxFixture fixture;
    fixture.model = CreateModel(GetOrtEnv(), std::move(config));
    EXPECT_EQ(fixture.model->HasCertifiedPagedHostViews(), expect_certified);
    fixture.decoder = dynamic_cast<DecoderOnly_Model*>(fixture.model.get());
    EXPECT_NE(fixture.decoder, nullptr);
    fixture.owner = MakeDoublesEngine(fixture.model, /*capacity=*/4, EosToken(*fixture.model)).engine;
    fixture.cache = MakePagedCache(fixture.model);
    fixture.params = CreateGeneratorParams(*fixture.model);
    fixture.state = std::make_unique<ModelIO>(*fixture.params, *fixture.model);
    return fixture;
  };

  auto baseline = make_fixture("0", false);
  auto candidate = make_fixture("1", true);
  ASSERT_NE(baseline.decoder, nullptr);
  ASSERT_NE(candidate.decoder, nullptr);
  ASSERT_TRUE(candidate.model->HasCertifiedPagedHostViews());

  const auto run_step = [&](MlxFixture& fixture,
                            const std::vector<std::shared_ptr<Request>>& requests,
                            const std::vector<int64_t>& token_ids,
                            const std::vector<int32_t>& cum_seqlens,
                            const std::vector<int32_t>& past_seqlens,
                            int64_t expected_bound_blocks) -> std::vector<float> {
    auto& state = *fixture.state;
    fixture.cache->UpdateState(state, requests);
    auto* backing_k = fixture.cache->Cache()[0].first;
    auto* backing_v = fixture.cache->Cache()[0].second;

    EXPECT_EQ(state.inputs_.size(), 3u);
    EXPECT_EQ(state.outputs_.size(), 2u);
    EXPECT_EQ(state.inputs_[0], state.outputs_[0]);
    EXPECT_EQ(state.inputs_[1], state.outputs_[1]);
    EXPECT_EQ(state.inputs_[0]->GetTensorRawData(), backing_k->GetTensorRawData());
    EXPECT_EQ(state.inputs_[1]->GetTensorRawData(), backing_v->GetTensorRawData());
    EXPECT_EQ(state.inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{expected_bound_blocks, kBlockSize, 1, kHeadSize}));
    EXPECT_EQ(state.inputs_[1]->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{expected_bound_blocks, kBlockSize, 1, kHeadSize}));

    auto& allocator = fixture.model->allocator_cpu_;
    const std::array<int64_t, 1> ids_shape{static_cast<int64_t>(token_ids.size())};
    auto ids_tensor = OrtValue::CreateTensor<int64_t>(allocator, ids_shape);
    std::copy(token_ids.begin(), token_ids.end(), ids_tensor->GetTensorMutableData<int64_t>());

    const std::array<int64_t, 1> cum_shape{static_cast<int64_t>(cum_seqlens.size())};
    auto cum_tensor = OrtValue::CreateTensor<int32_t>(allocator, cum_shape);
    std::copy(cum_seqlens.begin(), cum_seqlens.end(), cum_tensor->GetTensorMutableData<int32_t>());

    const std::array<int64_t, 1> past_shape{static_cast<int64_t>(past_seqlens.size())};
    auto past_tensor = OrtValue::CreateTensor<int32_t>(allocator, past_shape);
    std::copy(past_seqlens.begin(), past_seqlens.end(), past_tensor->GetTensorMutableData<int32_t>());

    const std::array<int64_t, 2> logits_shape{static_cast<int64_t>(token_ids.size()), kHeadSize};
    auto logits_tensor = OrtValue::CreateTensor<Ort::Float16_t>(allocator, logits_shape);

    const std::array<const char*, 6> input_names{
        "input_ids",
        "cumulative_sequence_lengths",
        "past_sequence_lengths",
        state.input_names_[0],
        state.input_names_[1],
        state.input_names_[2],
    };
    const std::array<const OrtValue*, 6> inputs{
        ids_tensor.get(),
        cum_tensor.get(),
        past_tensor.get(),
        state.inputs_[0],
        state.inputs_[1],
        state.inputs_[2],
    };
    const std::array<const char*, 3> output_names{
        "logits",
        state.output_names_[0],
        state.output_names_[1],
    };
    std::array<OrtValue*, 3> outputs{
        logits_tensor.get(),
        state.outputs_[0],
        state.outputs_[1],
    };

    fixture.decoder->session_decoder_->Run(nullptr, input_names.data(), inputs.data(),
                                           input_names.size(), output_names.data(), outputs.data(),
                                           output_names.size());

    const auto* half_logits = logits_tensor->GetTensorData<Ort::Float16_t>();
    std::vector<float> result(token_ids.size() * static_cast<size_t>(kHeadSize));
    for (size_t i = 0; i < result.size(); ++i) {
      result[i] = Float16ToFloat32(half_logits[i].value);
      EXPECT_TRUE(std::isfinite(result[i])) << "index " << i;
    }
    return result;
  };

  const auto expect_logits_close = [](const std::vector<float>& actual,
                                      const std::vector<float>& expected, const char* phase) {
    ASSERT_EQ(actual.size(), expected.size()) << phase;
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-3f) << phase << " index " << i;
    }
  };

  // Step 1: initial small bucket (request A prefills 2 tokens -> physical block 0 -> bucket 1).
  const std::array<int32_t, 2> prompt_a{1, 2};
  auto base_a = CreateRequestWithPrompt(baseline.owner, prompt_a);
  auto view_a = CreateRequestWithPrompt(candidate.owner, prompt_a);
  baseline.cache->Add(base_a);
  baseline.cache->AppendTokens(base_a);
  candidate.cache->Add(view_a);
  candidate.cache->AppendTokens(view_a);

  const auto step1_base = run_step(baseline, {base_a}, {1, 2}, {0, 2}, {0}, kCapacity);
  const auto step1_view = run_step(candidate, {view_a}, {1, 2}, {0, 2}, {0}, /*expected_bound_blocks=*/1);
  expect_logits_close(step1_view, step1_base, "step1_initial_small_bucket");

  // Step 2: bucket growth (request B prefills 16 tokens -> physical blocks 1..4 -> bucket 8)
  // while request A decodes a 3rd token attending to its cached block-0 KV.
  const std::array<int32_t, 16> prompt_b{2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3};
  auto base_b = CreateRequestWithPrompt(baseline.owner, prompt_b);
  auto view_b = CreateRequestWithPrompt(candidate.owner, prompt_b);
  baseline.cache->Add(base_b);
  baseline.cache->AppendTokens(base_b);
  candidate.cache->Add(view_b);
  candidate.cache->AppendTokens(view_b);

  std::vector<int64_t> step2_ids{3};
  step2_ids.insert(step2_ids.end(), prompt_b.begin(), prompt_b.end());
  const auto step2_base = run_step(baseline, {base_a, base_b}, step2_ids, {0, 1, 17}, {2, 0}, kCapacity);
  const auto step2_view = run_step(candidate, {view_a, view_b}, step2_ids, {0, 1, 17}, {2, 0},
                                   /*expected_bound_blocks=*/8);
  expect_logits_close(step2_view, step2_base, "step2_bucket_growth");

  // Step 3: bucket shrinkage (remove request B so only request A on block 0 remains -> bucket 1)
  // and decode request A's 4th token attending to all 3 cached tokens written across steps 1 and 2.
  baseline.cache->Remove(base_b);
  candidate.cache->Remove(view_b);

  const auto step3_base = run_step(baseline, {base_a}, {4}, {0, 1}, {3}, kCapacity);
  const auto step3_view = run_step(candidate, {view_a}, {4}, {0, 1}, {3}, /*expected_bound_blocks=*/1);
  expect_logits_close(step3_view, step3_base, "step3_bucket_shrinkage");

  // Step 4: verify reservation-driven growth and release-driven shrinkage through UpdateState.
  {
    const std::array requests{PagedCacheReservationRequest{view_a.get(), 21, false}};
    auto reservation = candidate.cache->Reserve(requests);
    candidate.cache->UpdateState(*candidate.state, {view_a}, reservation, 6);
    EXPECT_EQ(candidate.state->inputs_[0], candidate.state->outputs_[0]);
    EXPECT_EQ(candidate.state->inputs_[0]->GetTensorRawData(),
              candidate.cache->Cache()[0].first->GetTensorRawData());
    EXPECT_EQ(candidate.state->inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[0], 8);
  }
  candidate.cache->UpdateState(*candidate.state, {view_a});
  EXPECT_EQ(candidate.state->inputs_[0], candidate.state->outputs_[0]);
  EXPECT_EQ(candidate.state->inputs_[0]->GetTensorRawData(),
            candidate.cache->Cache()[0].first->GetTensorRawData());
  EXPECT_EQ(candidate.state->inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[0], 1);
}

TEST(PagedKeyValueCacheManifestTest, PackedScaleCapacityUsesExactBytes) {
  constexpr size_t payload = 16 * 2 * 256 * 4 * 128;
  constexpr size_t scales = 16 * 2 * 256 * 4 * 2;
  EXPECT_EQ(payload + scales, 4259840u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(1024 * (payload + scales), 1.0f, 0,
                                               payload + scales),
            921u);
  EXPECT_THROW(ComputePagedBlockCapacityFromBytes(1024, 1.0f, 0, 0), std::invalid_argument);
  EXPECT_THROW(ComputePagedBlockCapacityFromBytes(1024, 1.0f, 0, 1,
                                                  std::numeric_limits<size_t>::max()),
               std::overflow_error);
}

TEST(PagedKeyValueCacheManifestTest, ScaleCachesBindAliasesAndPreserveBlockTableOffset) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  auto cache = MakePagedCache(model);
  auto params = CreateGeneratorParams(*model);
  ModelIO state(*params, *model);
  EXPECT_EQ(PagedKeyValueCacheBytesPerBlock(model), 96u);
  cache->UpdateState(state, {});
  ASSERT_EQ(state.inputs_.size(), 9u);
  ASSERT_EQ(state.outputs_.size(), 8u);
  EXPECT_STREQ(state.input_names_[8], "block_table");
  for (size_t index = 4; index < 8; ++index) {
    EXPECT_EQ(state.inputs_[index], state.outputs_[index]);
    EXPECT_EQ(state.inputs_[index]->GetTensorTypeAndShapeInfo()->GetShape(),
              std::vector<int64_t>({128, 4, 1}));
    EXPECT_EQ(state.inputs_[index]->GetTensorTypeAndShapeInfo()->GetElementType(),
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    const auto* scale_bytes = static_cast<const uint8_t*>(state.inputs_[index]->GetTensorRawData());
    for (size_t offset = 0; offset < 128 * 4 * sizeof(Ort::Float16_t); ++offset) {
      EXPECT_EQ(scale_bytes[offset], 0u);
    }
  }
  EXPECT_STREQ(state.input_names_[4], "past_key_values.1.key_scale");
  EXPECT_STREQ(state.output_names_[7], "present.4.value_scale");
  auto* first_scale = state.inputs_[4];
  cache->UpdateState(state, {});
  EXPECT_EQ(state.inputs_[4], first_scale);
  EXPECT_STREQ(state.input_names_[8], "block_table");
}

// Executable coverage for the aliasing contract: the ONNX graph actually runs with every scale
// buffer bound as both a past input and a present output, across a prefill step and several decode
// steps. The bind-level test above can only show that the pointers match; this one shows ORT
// accepts the aliased binding for a real session run and that the Engine keeps stepping with it.
TEST(PagedKeyValueCacheManifestTest, RunsPrefillAndDecodeStepsWithAliasedScaleBuffers) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  auto engine = std::make_shared<Engine>(model);
  auto request = CreateEngineRequest(engine);
  TurnOptions options;
  options.max_generated_tokens = 4;
  options.min_generated_tokens = 4;
  const std::array<int32_t, 3> prompt{2, 3, 4};
  request->BeginTurn(prompt, options);

  std::array<EngineEvent, 8> events;
  std::vector<int32_t> generated;
  for (int step = 0; step < 32 && !request->IsTurnComplete(); ++step) {
    const size_t count = engine->Run(events);
    for (size_t i = 0; i < count; ++i) {
      if (events[i].request.get() == request.get() && (events[i].flags & EngineEventFlagToken)) {
        generated.push_back(events[i].token);
      }
    }
  }
  EXPECT_TRUE(request->IsTurnComplete());
  EXPECT_EQ(generated.size(), 4u);
  EXPECT_TRUE(ValidateRequestInvariants(request->Snapshot()).empty());
}

// This executes the hybrid graph rather than an executor double. Two four-token target blocks are
// enough for the retained four-token prefix and the private suffix of a five-token prompt. The
// matching fixed-state checkpoint leases the retained block while planning; that protection must
// not make the planner charge the already-resident block a second time.
TEST(PagedKeyValueCacheManifestTest, HybridExactFitPrefixAdmissionMakesBoundedEngineProgress) {
  const std::array<int32_t, 5> prompt{5, 9, 13, 7, 8};
  const auto load_model = [](bool prefix_caching) {
    auto config = CreateConfig(
        GetOrtEnv(), MODEL_PATH "engine/synthetic-composite-exact-fit");
    config->search.chunk_size = 4;
    auto& batching = *config->engine.dynamic_batching;
    batching.block_size = 4;
    batching.num_blocks = 2;
    batching.max_batch_size = 3;
    batching.prefix_caching = prefix_caching;
    return CreateModel(GetOrtEnv(), std::move(config));
  };
  const auto begin = [&](const std::shared_ptr<Engine>& engine) {
    auto request = CreateEngineRequest(engine);
    TurnOptions options;
    options.min_generated_tokens = 1;
    options.max_generated_tokens = 1;
    request->BeginTurn(prompt, options);
    return request;
  };
  const auto drain_one = [](Engine& engine, const std::shared_ptr<Request>& request) {
    std::vector<int32_t> output;
    std::array<EngineEvent, 8> events;
    for (size_t attempt = 0; attempt < 8 && !request->IsTurnComplete(); ++attempt) {
      const size_t count = engine.Run(events);
      for (size_t index = 0; index < count; ++index) {
        EXPECT_EQ(events[index].flags & EngineEventFlagFailed, 0u);
        if (events[index].request == request &&
            (events[index].flags & EngineEventFlagToken)) {
          output.push_back(events[index].token);
        }
      }
    }
    EXPECT_TRUE(request->IsTurnComplete());
    EXPECT_EQ(output.size(), 1u);
    return output;
  };

  auto baseline_engine = std::make_shared<Engine>(load_model(false));
  auto baseline_request = begin(baseline_engine);
  const auto baseline = drain_one(*baseline_engine, baseline_request);

  auto model = load_model(true);
  auto dependencies = Engine::CreateDependencies(model);
  auto cache = dependencies.cache_manager;
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  auto cold = begin(engine);
  EXPECT_EQ(drain_one(*engine, cold), baseline);
  cold->Close();
  std::array<EngineEvent, 8> events;
  EXPECT_EQ(engine->Run(events), 0u);

  const auto retained = cache->Snapshot();
  ASSERT_EQ(retained.total_blocks, 2u);
  EXPECT_EQ(retained.free_blocks, 1u);
  ASSERT_EQ(retained.blocks.size(), 1u);
  EXPECT_TRUE(retained.blocks.front().indexed);
  EXPECT_EQ(retained.blocks.front().ref_count, 1u);
  EXPECT_TRUE(ValidateCacheInvariants(retained).empty());

  // Keep substantially more fixed-checkpoint hits queued than the batch limit. Planning must not
  // rebuild global leased ancestry for every deferred candidate, while the two-block pool still
  // admits only the one request whose private suffix fits.
  std::vector<std::shared_ptr<Request>> warm;
  constexpr size_t kQueuedWarmRequests = 16;
  warm.reserve(kQueuedWarmRequests);
  for (size_t index = 0; index < kQueuedWarmRequests; ++index) {
    warm.push_back(begin(engine));
  }
  const size_t first_count = engine->Run(events);
  ASSERT_GT(first_count, 0u) << "An exact-fit prefix hit must not loop CapacityDeferred.";
  EXPECT_TRUE(warm[0]->IsTurnComplete());
  EXPECT_EQ(warm[0]->TurnCachedPromptTokens(), 4u);
  std::vector<int32_t> first_output;
  for (size_t index = 0; index < first_count; ++index) {
    EXPECT_EQ(events[index].flags & EngineEventFlagFailed, 0u);
    if (events[index].request == warm[0] &&
        (events[index].flags & EngineEventFlagToken)) {
      first_output.push_back(events[index].token);
    }
  }
  EXPECT_EQ(first_output, baseline);

  const auto occupied = cache->Snapshot();
  EXPECT_EQ(occupied.free_blocks, 0u);
  EXPECT_TRUE(ValidateCacheInvariants(occupied).empty());
  const size_t deferred_count = engine->Run(events);
  ASSERT_GT(deferred_count, 0u);
  EXPECT_EQ(events[0].flags, EngineEventFlagCapacityBlocked);
  EXPECT_EQ(events[0].error_code, EngineErrorCode::CapacityDeferred);
  EXPECT_EQ(warm[1]->ProcessedSequenceLength(), 0);
  EXPECT_EQ(warm[2]->ProcessedSequenceLength(), 0);

  warm[0]->Close();
  for (size_t request_index = 1; request_index < warm.size(); ++request_index) {
    const auto output = drain_one(*engine, warm[request_index]);
    EXPECT_EQ(output, baseline);
    EXPECT_EQ(warm[request_index]->TurnCachedPromptTokens(), 4u);
    EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
    warm[request_index]->Close();
  }
  EXPECT_EQ(engine->Run(events), 0u);
  const auto final = cache->Snapshot();
  EXPECT_EQ(final.free_blocks, 1u);
  ASSERT_EQ(final.blocks.size(), 1u);
  EXPECT_TRUE(final.blocks.front().indexed);
  EXPECT_EQ(final.blocks.front().ref_count, 1u);
  EXPECT_TRUE(ValidateCacheInvariants(final).empty());
}

// The scale buffers are Engine-owned and updated in place, so both sides of the binding must point
// at one allocation and that allocation must survive the step boundary. If a step ever bound a
// fresh buffer for the present side, the scales it produced would be discarded and the next step
// would dequantize the block it had just written against stale data.
TEST(PagedKeyValueCacheManifestTest, ScaleBuffersStayAliasedAndPersistAcrossSteps) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  auto cache = MakePagedCache(model);
  auto params = CreateGeneratorParams(*model);
  ModelIO state(*params, *model);

  cache->UpdateState(state, {});
  ASSERT_EQ(state.inputs_.size(), 9u);
  ASSERT_EQ(state.outputs_.size(), 8u);
  std::array<const void*, 4> first_step_data{};
  for (size_t index = 4; index < 8; ++index) {
    ASSERT_EQ(state.inputs_[index], state.outputs_[index]);
    // One buffer, two distinct graph names: the model reads `past` and writes `present`.
    ASSERT_STRNE(state.input_names_[index], state.output_names_[index]);
    first_step_data[index - 4] = state.inputs_[index]->GetTensorRawData();
    ASSERT_NE(first_step_data[index - 4], nullptr);
  }

  // Stands in for the model's in-place scale update: the synthetic graph does not quantize, so the
  // observable contract here is buffer identity and persistence, not the scale values themselves.
  static_cast<uint8_t*>(state.outputs_[4]->GetTensorMutableRawData())[0] = 0xAB;

  cache->UpdateState(state, {});
  ASSERT_EQ(state.inputs_.size(), 9u);
  ASSERT_EQ(state.outputs_.size(), 8u);
  for (size_t index = 4; index < 8; ++index) {
    EXPECT_EQ(state.inputs_[index], state.outputs_[index]);
    EXPECT_EQ(state.inputs_[index]->GetTensorRawData(), first_step_data[index - 4]);
  }
  EXPECT_EQ(static_cast<const uint8_t*>(state.inputs_[4]->GetTensorRawData())[0], 0xABu);
  EXPECT_STREQ(state.input_names_[8], "block_table");
}

TEST(PagedKeyValueCacheManifestTest, RequiresScaleTemplatesAsAPair) {
  for (int field = 0; field < 4; ++field) {
    auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
    auto& inputs = model->config_->model.decoder.inputs;
    auto& outputs = model->config_->model.decoder.outputs;
    switch (field) {
      case 0:
        inputs.past_key_scale_names.clear();
        break;
      case 1:
        inputs.past_value_scale_names.clear();
        break;
      case 2:
        outputs.present_key_scale_names.clear();
        break;
      default:
        outputs.present_value_scale_names.clear();
        break;
    }
    try {
      static_cast<void>(MakePagedCache(model));
      FAIL() << "Expected an unpaired scale template to be rejected, field " << field;
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("both a past and a present"), std::string::npos)
          << "field " << field << ": " << error.what();
    }
  }
  // Clearing both sides of one side-of-cache is the supported way to bind fewer scale caches.
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  model->config_->model.decoder.inputs.past_value_scale_names.clear();
  model->config_->model.decoder.outputs.present_value_scale_names.clear();
  auto cache = MakePagedCache(model);
  auto params = CreateGeneratorParams(*model);
  ModelIO state(*params, *model);
  cache->UpdateState(state, {});
  // Two layers of key/value, one key scale per layer, then the block table.
  EXPECT_EQ(state.inputs_.size(), 7u);
  EXPECT_EQ(state.outputs_.size(), 6u);
  EXPECT_STREQ(state.input_names_[6], "block_table");
  EXPECT_EQ(PagedKeyValueCacheBytesPerBlock(model), 80u);
}

// Byte accounting reads the element type per layer while allocation commits to one type for the
// whole pool, so the two agree only if every binding shares a type. Tie them together directly:
// the bytes the pool actually holds must equal bytes-per-block times the block count that sizing
// produced, for both the plain and the per-token quantized fixture.
TEST(PagedKeyValueCacheManifestTest, AccountingMatchesAllocatedBytesAndTypes) {
  for (const char* path : {MODEL_PATH "engine/synthetic-paged",
                           MODEL_PATH "engine/synthetic-paged-scales"}) {
    auto model = CreateModel(GetOrtEnv(), path);
    auto cache = MakePagedCache(model);
    auto params = CreateGeneratorParams(*model);
    ModelIO state(*params, *model);
    cache->UpdateState(state, {});

    const auto kv = cache->Cache();
    ASSERT_FALSE(kv.empty()) << path;
    const auto kv_type = kv.front().first->GetTensorTypeAndShapeInfo()->GetElementType();
    const int64_t blocks = kv.front().first->GetTensorTypeAndShapeInfo()->GetShape()[0];

    const auto& decoder = model->config_->model.decoder;
    for (const int layer : {1, 4}) {
      EXPECT_EQ(model->session_info_.GetInputDataType(
                    ComposeKeyValueName(decoder.inputs.past_key_names, layer)),
                kv_type)
          << path;
      EXPECT_EQ(model->session_info_.GetInputDataType(
                    ComposeKeyValueName(decoder.inputs.past_value_names, layer)),
                kv_type)
          << path;
      EXPECT_EQ(model->session_info_.GetOutputDataType(
                    ComposeKeyValueName(decoder.outputs.present_key_names, layer)),
                kv_type)
          << path;
      EXPECT_EQ(model->session_info_.GetOutputDataType(
                    ComposeKeyValueName(decoder.outputs.present_value_names, layer)),
                kv_type)
          << path;
    }

    // Every cache and scale tensor is bound on both sides, so outputs_ counts exactly the buffers
    // the pool owns. Neither fixture is windowed, so all of them are billed per full-attention
    // block by PagedKeyValueCacheBytesPerBlock.
    size_t allocated_bytes = 0;
    for (size_t index = 0; index < state.outputs_.size(); ++index) {
      const auto info = state.inputs_[index]->GetTensorTypeAndShapeInfo();
      size_t elements = 1;
      for (const auto dimension : info->GetShape()) {
        elements *= static_cast<size_t>(dimension);
      }
      allocated_bytes += elements * Ort::SizeOf(info->GetElementType());
    }
    EXPECT_EQ(allocated_bytes,
              PagedKeyValueCacheBytesPerBlock(model) * static_cast<size_t>(blocks))
        << path;
  }
}

TEST(PagedKeyValueCacheManifestTest, RejectsScaleBlockCountMismatch) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  model->config_->engine.dynamic_batching->num_blocks = 64;
  EXPECT_THROW(MakePagedCache(model), std::runtime_error);
}

// A configured scale template whose expanded input the session lacks must fail while the cache is built, not leave the
// scale cache unbound until the first model run.
TEST(PagedKeyValueCacheManifestTest, RejectsConfiguredScaleCacheMissingFromTheSession) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  model->config_->model.decoder.inputs.past_key_scale_names = "past_key_values.%d.missing_scale";
  try {
    static_cast<void>(MakePagedCache(model));
    FAIL() << "Expected a configured scale cache without a session input to be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("Paged scale cache input was not found: past_key_values.1.missing_scale"),
              std::string::npos)
        << error.what();
  }
}

// The synthetic graph stores float32 caches: a strict int8 declaration must reject that layout when the model loads
// rather than size and bind int8 caches the graph does not declare. A relaxed declaration accepts the graph's layout.
TEST(PagedKeyValueCacheManifestTest, StrictKvFormatRejectsALayoutTheGraphDoesNotStore) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  config->model.decoder.kv_cache.emplace();
  config->model.decoder.kv_cache->format.preset = "int8";
  try {
    static_cast<void>(CreateModel(GetOrtEnv(), std::move(config)));
    FAIL() << "Expected the float32 session layout to be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("'past_key_values.1.key', but the session declares float32 storage "
                                             "instead of int8"),
              std::string::npos)
        << error.what();
  }

  config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  config->model.decoder.kv_cache.emplace();
  config->model.decoder.kv_cache->format.preset = "int8";
  config->model.decoder.kv_cache->format.strict = false;
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  EXPECT_NO_THROW(static_cast<void>(MakePagedCache(model)));

  // The declaration is relaxed only through kv_cache.format.strict: the ORT session entry is rejected, not ignored.
  config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  config->model.decoder.kv_cache.emplace();
  config->model.decoder.kv_cache->format.preset = "int8";
  config->model.decoder.session_options.config_entries.emplace_back("session.kv_cache.strict", "0");
  try {
    static_cast<void>(CreateModel(GetOrtEnv(), std::move(config)));
    FAIL() << "session.kv_cache.strict was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("'session.kv_cache.strict' is not supported"), std::string::npos)
        << error.what();
  }
}

TEST(PagedKeyValueCacheManifestTest, StrictKvFormatValidatesPipelineStagesRegardlessOfFilename) {
  const auto make_pipeline_config = [](const std::string& preset, bool strict) {
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
    const std::string stage_filename = config->model.decoder.filename;
    config->model.type = "decoder-pipeline";
    // Use a different top-level decoder filename so validation cannot rely on filename matching.
    config->model.decoder.filename = "unused-top-level-decoder.onnx";
    config->model.decoder.kv_cache.emplace();
    config->model.decoder.kv_cache->format.preset = preset;
    config->model.decoder.kv_cache->format.strict = strict;
    auto& stage = config->model.decoder.pipeline.emplace_back();
    stage.model_id = "stage0";
    stage.filename = stage_filename;
    return config;
  };

  // A strict declaration rejects a stage graph that stores float32 caches.
  try {
    static_cast<void>(CreateModel(GetOrtEnv(), make_pipeline_config("int8", true)));
    FAIL() << "Expected strict pipeline stage to reject the float32 layout";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("'past_key_values.1.key', but the session declares float32 storage "
                                             "instead of int8"),
              std::string::npos)
        << error.what();
  }

  // The declaration covers every stage graph, whatever session options the stage uses.
  {
    auto config = make_pipeline_config("int8", true);
    config->model.decoder.pipeline[0].session_options.emplace();
    config->model.decoder.pipeline[0].inherit_session_options = false;
    EXPECT_THROW(static_cast<void>(CreateModel(GetOrtEnv(), std::move(config))), std::runtime_error);
  }

  // A relaxed declaration accepts the stage graph's own layout.
  EXPECT_NO_THROW(static_cast<void>(CreateModel(GetOrtEnv(), make_pipeline_config("int8", false))));

  // Recreating a reset pipeline stage re-validates its effective KV layout.
  {
    auto config = make_pipeline_config("int8", false);
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    auto* pipeline_model = dynamic_cast<DecoderOnlyPipelineModel*>(model.get());
    ASSERT_NE(pipeline_model, nullptr);
    pipeline_model->config_->model.decoder.kv_cache->format.strict = true;
    pipeline_model->sessions_[0].reset();

    auto params = CreateGeneratorParams(*model);
    IntermediatePipelineState stage_state{*pipeline_model, *params, 0};
    DeviceSpan<int32_t> empty_tokens;
    DeviceSpan<int32_t> empty_indices;
    try {
      static_cast<void>(stage_state.Run(0, empty_tokens, empty_indices));
      FAIL() << "Expected pipeline stage recreation to reject the float32 layout";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("declares float32 storage instead of int8"), std::string::npos)
          << error.what();
    }
    EXPECT_EQ(pipeline_model->sessions_[0], nullptr);
  }
}

TEST(PagedKeyValueCacheManifestTest, RejectsMalformedAndDuplicateScaleTemplates) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  model->config_->model.decoder.inputs.past_key_scale_names = "scale.%s";
  EXPECT_THROW(MakePagedCache(model), std::runtime_error);
  model->config_->model.decoder.inputs.past_key_scale_names =
      model->config_->model.decoder.inputs.past_value_scale_names;
  EXPECT_THROW(MakePagedCache(model), std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, RejectsRankFourTensorAsScaleCache) {
  auto model = LoadSyntheticPagedModel();
  auto& inputs = model->config_->model.decoder.inputs;
  auto& outputs = model->config_->model.decoder.outputs;
  // ValidateScaleBindings seeds its uniqueness set from the key/value templates and rejects a
  // colliding scale name before ScaleCacheType ever inspects the tensor, and the past/present
  // templates are required as a pair. Aliasing both key bindings onto their value counterparts
  // frees "past_key_values.%d.key" and "present.%d.key" to stand in for a wrongly shaped scale
  // pair, so the rank check is the guard that actually fires.
  inputs.past_key_names = inputs.past_value_names;
  outputs.present_key_names = outputs.present_value_names;
  inputs.past_key_scale_names = "past_key_values.%d.key";
  outputs.present_key_scale_names = "present.%d.key";
  try {
    static_cast<void>(MakePagedCache(model));
    FAIL() << "Expected a rank-four tensor to be rejected as a scale cache";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("rank three"), std::string::npos) << error.what();
  }
}

TEST(PagedKeyValueCacheManifestTest, ReportsScaleGeometryMismatchPerDimension) {
  {
    auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
    model->config_->engine.dynamic_batching->block_size = 8;
    try {
      static_cast<void>(MakePagedCache(model));
      FAIL() << "Expected a block-size mismatch to be rejected";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("block-size dimension"), std::string::npos)
          << error.what();
    }
  }
  {
    auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
    model->config_->model.decoder.num_key_value_heads = 2;
    try {
      static_cast<void>(MakePagedCache(model));
      FAIL() << "Expected a head-count mismatch to be rejected";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("head dimension"), std::string::npos)
          << error.what();
    }
  }
}

// The scale shape check must use the same wildcard-tolerant comparison the state manifest applies
// to key/value bindings: the model builder emits symbolic num_blocks and block_size dims, so an
// exact vector comparison would reject a present/past pair that differs only in which dims the
// exporter happened to resolve.
TEST(PagedKeyValueCacheManifestTest, ScaleShapeComparisonTreatsSymbolicDimsAsWildcards) {
  EXPECT_TRUE(StateShapesCompatible({-1, 4, 1}, {128, 4, 1}));
  EXPECT_TRUE(StateShapesCompatible({128, -1, 1}, {-1, 4, 1}));
  EXPECT_FALSE(StateShapesCompatible({128, 4, 1}, {128, 4, 2}));
  EXPECT_FALSE(StateShapesCompatible({128, 4, 1}, {128, 4}));
}

TEST(PagedKeyValueCacheManifestTest, BlockCapacityUsesParticipatingLayerCount) {
  // Bytes one block costs across `layers` full-attention layers of the geometry used below:
  // block_size 4 * one KV head * head width 2 * 2-byte elements * two caches (key and value).
  const auto primary_bytes = [](size_t layers) { return size_t{4} * 1 * 2 * 2 * 2 * layers; };
  ASSERT_EQ(primary_bytes(2), 64u);
  ASSERT_EQ(primary_bytes(6), 192u);

  // 10240 bytes at the default 90% utilization leaves a 9216-byte budget.
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, primary_bytes(2)), 144u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, primary_bytes(6)), 48u);

  // One auxiliary layer with the same geometry adds 32 bytes to the primary model's 64 bytes per
  // block, so both pools together fit 96 blocks in the same 90%-adjusted memory budget.
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, primary_bytes(2), 32), 96u);

  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 1024, primary_bytes(2)), 128u);

  EXPECT_THROW(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 9216, primary_bytes(2)),
               std::runtime_error);
  EXPECT_THROW(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, primary_bytes(2),
                                                  std::numeric_limits<size_t>::max()),
               std::overflow_error);
}

TEST(PagedKeyValueCacheManifestTest, DeviceBudgetCountsAllocatedStartupStateBeforePendingReservations) {
  const auto available = DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192, 0);
  EXPECT_EQ(available, 4096u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBudget(available, 0, 64), 64u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBudget(available, 1024, 64), 48u);
  EXPECT_THROW(ComputePagedBlockCapacityFromBudget(available, 4096, 64),
               std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, DeviceBudgetClampsToPhysicalFreeMemoryAndHandlesIncreases) {
  EXPECT_EQ(DeviceMemoryBudgetAvailableBytes(12288, 10240, 5120, 0), 5120u);
  EXPECT_EQ(DeviceMemoryBudgetAvailableBytes(6144, 10240, 12288, 0), 6144u);
  EXPECT_EQ(DeviceMemoryBudgetAvailableBytes(std::numeric_limits<uint64_t>::max(), 10240, 5120, 0), 5120u);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(2048, 10240, 8192, 0), std::runtime_error);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(1024, 10240, 8192, 0), std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, DeviceBudgetSubtractsHeadroomOnceBeforePendingReservations) {
  const auto available = DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192, 1024);
  EXPECT_EQ(available, 3072u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBudget(available, 1024, 64, 32), 21u);
  EXPECT_EQ(DeviceMemoryBudgetAvailableBytes(12288, 10240, 5120, 1024), 4096u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBudget(4096, 0, 64), 64u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(4096, 1.0f, 0, 64), 57u);
}

TEST(PagedKeyValueCacheManifestTest, DeviceBudgetRejectsMissingOrExhaustedHeadroom) {
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192, std::nullopt), std::runtime_error);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192, 4096), std::runtime_error);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192, 4097), std::runtime_error);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(12288, 10240, 5120, 5120), std::runtime_error);
  EXPECT_THROW(DeviceMemoryBudgetAvailableBytes(6144, 10240, 8192,
                                                std::numeric_limits<uint64_t>::max()),
               std::runtime_error);
  EXPECT_THROW(ComputePagedBlockCapacityFromBudget(4096, 4096, 64), std::runtime_error);
}

// The production path: per-block bytes come from the graph, and capacity divides the budget by
// them. The quantized fixture pays 96 bytes per block against the plain fixture's 64 because each
// layer adds two float16 scales per slot, so the same budget holds fewer blocks.
TEST(PagedKeyValueCacheManifestTest, CapacityUsesBytesPerBlockFromTheGraph) {
  const size_t plain_bytes = PagedKeyValueCacheBytesPerBlock(LoadSyntheticPagedModel());
  const size_t scaled_bytes = PagedKeyValueCacheBytesPerBlock(
      CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales"));
  EXPECT_EQ(plain_bytes, 64u);
  EXPECT_EQ(scaled_bytes, 96u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, plain_bytes), 144u);
  EXPECT_EQ(ComputePagedBlockCapacityFromBytes(10240, 1.0f, 0, scaled_bytes), 96u);
}

TEST(PagedKeyValueCacheManifestTest, RejectsPerBlockByteOverflow) {
  auto model = LoadSyntheticPagedModel();
  model->config_->engine.dynamic_batching->block_size = std::numeric_limits<size_t>::max();
  EXPECT_THROW(PagedKeyValueCacheBytesPerBlock(model), std::overflow_error);
}

TEST(PagedKeyValueCacheManifestTest, ExplicitBlockCountCoversBothPools) {
  // Without a head, an explicit num_blocks is used verbatim.
  EXPECT_EQ(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/100,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/0),
      100u);

  // num_blocks is the combined budget: 100 blocks of 64 bytes is 6400 bytes, which holds 66 blocks
  // of the 96 bytes one target block plus one head block cost together.
  EXPECT_EQ(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/100,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/32),
      66u);

  // DSpark also reserves fixed spill blocks for each active query. Deduct those bytes from the
  // configured budget before splitting the remainder between target and drafter blocks.
  EXPECT_EQ(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/100,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/32,
          /*auxiliary_reserved_memory_bytes=*/1024),
      56u);

  EXPECT_THROW(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/16,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/32,
          /*auxiliary_reserved_memory_bytes=*/1024),
      std::runtime_error);

  // Fixed auxiliary state, including a preallocated windowed drafter pool, also consumes the
  // configured budget when there is no per-block head.
  EXPECT_EQ(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/100,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/0,
          /*auxiliary_reserved_memory_bytes=*/64),
      99u);

  // A budget too small to leave a block for each pool is rejected rather than silently allocating
  // an extra head pool outside the configured sizing contract.
  EXPECT_THROW(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/1,
          /*primary_bytes_per_block=*/32,
          /*auxiliary_bytes_per_block=*/64),
      std::runtime_error);

  EXPECT_THROW(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/std::numeric_limits<size_t>::max(),
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/32),
      std::runtime_error);

  EXPECT_THROW(
      ResolveConfiguredPagedBlockCount(
          /*configured_num_blocks=*/1,
          /*primary_bytes_per_block=*/64,
          /*auxiliary_bytes_per_block=*/0,
          /*auxiliary_reserved_memory_bytes=*/64),
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, AllocatesSparseSlidingAndFullLayerCaches) {
  auto model = LoadSyntheticPagedModel();
  model->config_->engine.dynamic_batching->prefix_caching = false;
  auto& decoder = model->config_->model.decoder;
  decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
  decoder.sliding_window->window_size = 4;
  decoder.sliding_window->layers = {1};
  decoder.inputs.block_table_windowed = decoder.inputs.block_table;
  model->config_->search.chunk_size = 4;

  auto cache = MakePagedCache(model);
  const auto values = cache->Cache();

  ASSERT_EQ(values.size(), 2u);
  EXPECT_EQ(
      values[0].first->GetTensorTypeAndShapeInfo()->GetShape(),
      std::vector<int64_t>({16, 4, 1, 1}));
  EXPECT_EQ(
      values[1].first->GetTensorTypeAndShapeInfo()->GetShape(),
      std::vector<int64_t>({128, 4, 1, 1}));
}

TEST(PagedKeyValueCacheManifestTest, RemovalReusesCommittedSlidingWindowCapacity) {
  auto model = LoadSyntheticPagedModel();
  model->config_->engine.dynamic_batching->prefix_caching = false;
  auto& decoder = model->config_->model.decoder;
  decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
  decoder.sliding_window->window_size = 4;
  decoder.sliding_window->layers = {1};
  decoder.inputs.block_table_windowed = decoder.inputs.block_table;
  model->config_->search.chunk_size = 4;
  auto assign_target =
      MakeDoublesEngine(model, /*capacity=*/2, EosToken(*model)).engine;
  auto cache = MakePagedCache(model);

  auto first = CreateRequestWithPrompt(
      assign_target, std::array<int32_t, 4>{2, 3, 4, 5});
  cache->Add(first);
  cache->AppendTokens(first);
  const auto before = cache->Snapshot();
  ASSERT_EQ(before.requests.size(), 1u);

  cache->Remove(first);

  EXPECT_FALSE(cache->OwnsRequest(first.get()));
  const auto removed = cache->Snapshot();
  EXPECT_TRUE(removed.requests.empty());
  EXPECT_EQ(removed.free_blocks, removed.total_blocks);

  auto second = CreateRequestWithPrompt(
      assign_target, std::array<int32_t, 4>{6, 7, 8, 9});
  cache->Add(second);
  cache->AppendTokens(second);
  EXPECT_TRUE(cache->OwnsRequest(second.get()));
}

TEST(PagedKeyValueCacheManifestTest, DflashPrefixRestoresPrivateWindowRingsAndQuantizationScales) {
  for (const char* path : {MODEL_PATH "engine/synthetic-paged",
                           MODEL_PATH "engine/synthetic-paged-scales"}) {
    SCOPED_TRACE(path);
    auto model = CreateModel(GetOrtEnv(), path);
    auto& batching = *model->config_->engine.dynamic_batching;
    batching.prefix_caching = true;
    batching.max_snapshots = 2;
    batching.dflash2_max_snapshots = 2;
    batching.snapshot_cache.ram_bytes = 1 << 20;
    model->config_->model.dflash2.filename = "draft.onnx";
    model->config_->model.dflash2.sliding_window = 0;
    auto& decoder = model->config_->model.decoder;
    decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
    decoder.sliding_window->window_size = 4;
    decoder.sliding_window->layers = {1};
    decoder.inputs.block_table_windowed = decoder.inputs.block_table;
    model->config_->search.chunk_size = 4;
    // The scale fixture declares 128 blocks in both pools: 64 two-block rings and 128 primary blocks.
    batching.max_batch_size = 64;
    const size_t primary_block_bytes = PagedKeyValueCacheBytesPerBlock(model);
    batching.num_blocks = 128 + (128 + primary_block_bytes - 1) / primary_block_bytes;
    ASSERT_TRUE(ResolvePrefixCachingEnabled(model, 1));
    auto cache = std::make_unique<PagedKeyValueCache>(model, 1);
    ASSERT_GT(cache->Snapshot().total_blocks, 0u);
    ASSERT_GT(cache->Snapshot().window_blocks.blocks_per_request, 0u);
    auto storage = std::make_shared<PrefixSnapshotCache>(
        std::array<size_t, 3>{0, 1 << 20, 0}, 1);
    cache->InitializeSnapshotCache(storage);
    ASSERT_TRUE(cache->WindowPrefixSnapshotEnabled());
    auto owner = MakeDoublesEngine(model, 2, EosToken(*model)).engine;
    const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto first = CreateRequestWithPrompt(owner, std::span<const int32_t>{prompt}.first(8));
    {
      const std::array requests{PagedCacheReservationRequest{first.get(), 8, true, 8}};
      auto reservation = cache->Reserve(requests);
      reservation.Commit();
    }
    const auto source = cache->Snapshot();
    const auto& source_blocks = source.window_blocks.requests.front().block_ids;
    auto params = CreateGeneratorParams(*model);
    ModelIO state(*params, *model);
    cache->UpdateState(state, {first});
    std::vector<size_t> window_outputs;
    std::vector<std::vector<std::vector<uint8_t>>> expected;
    for (size_t output = 0; output < state.outputs_.size(); ++output) {
      auto* value = state.outputs_[output];
      const auto info = value->GetTensorTypeAndShapeInfo();
      if (std::string{state.output_names_[output]}.find("present.1.") != 0) continue;
      window_outputs.push_back(output);
      const size_t block_bytes =
          info->GetElementCount() * Ort::SizeOf(info->GetElementType()) / source.window_blocks.total_blocks;
      auto* bytes = value->GetTensorMutableData<uint8_t>();
      for (size_t block = 0; block < source.window_blocks.total_blocks; ++block) {
        std::fill_n(bytes + block * block_bytes, block_bytes,
                    static_cast<uint8_t>(17 + output * 3 + block));
      }
      std::vector<std::vector<uint8_t>> ring;
      for (const auto block : source_blocks) {
        ring.emplace_back(bytes + block * block_bytes, bytes + (block + 1) * block_bytes);
      }
      expected.push_back(std::move(ring));
    }
    ASSERT_GE(window_outputs.size(), 2u);
    auto window = cache->CaptureWindowPrefix(first.get(), 8);
    ASSERT_NE(window, nullptr);
    EXPECT_EQ(PagedWindowPrefixCheckpointBytes(model), window->bytes);
    cache->SealCommittedBlocks(first.get(), prompt);
    auto boundary = cache->DraftBoundary(first.get(), 8);
    ASSERT_TRUE(boundary.has_value());
    auto generation = std::make_shared<int>(0);
    auto checkpoint = std::make_shared<Dflash2PrefixCheckpoint>();
    checkpoint->token_count = 8;
    checkpoint->target_mapped = true;
    checkpoint->target_generation = generation;
    checkpoint->target_window = window;
    ASSERT_TRUE(cache->AttachDraftCheckpoint(*boundary, checkpoint));
    checkpoint.reset();
    window.reset();
    cache->Remove(first);
    auto match = cache->MatchPrefix(prompt, 8);
    ASSERT_EQ(match.token_count, 8u);
    auto competing = std::make_shared<PagedWindowPrefixCheckpoint>();
    competing->type = match.target_window_checkpoint->type;
    competing->shapes = match.target_window_checkpoint->shapes;
    EXPECT_FALSE(storage->Allocate(competing, model->p_device_kvcache_, "paged-window", 2));
    for (size_t output : window_outputs) {
      auto* value = state.outputs_[output];
      const auto info = value->GetTensorTypeAndShapeInfo();
      std::fill_n(value->GetTensorMutableData<uint8_t>(),
                  info->GetElementCount() * Ort::SizeOf(info->GetElementType()), uint8_t{0xEE});
    }
    auto second = CreateRequestWithPrompt(owner, prompt);
    const std::array requests{PagedCacheReservationRequest{second.get(), 9, true, 9, &match}};
    auto reservation = cache->Reserve(requests);
    cache->RestoreWindowPrefix(second.get(), match, reservation);
    reservation.Commit();
    const auto destination = cache->Snapshot();
    const auto& destination_blocks = destination.window_blocks.requests.front().block_ids;
    for (size_t output = 0; output < window_outputs.size(); ++output) {
      const auto* bytes = state.outputs_[window_outputs[output]]->GetTensorData<uint8_t>();
      const size_t block_bytes = expected[output].front().size();
      for (size_t block = 0; block < destination_blocks.size(); ++block) {
        const auto offset = destination_blocks[block] * block_bytes;
        EXPECT_EQ(std::vector<uint8_t>(bytes + offset, bytes + offset + block_bytes), expected[output][block]);
      }
    }
    cache->Remove(second);
  }
}

TEST(PagedKeyValueCacheManifestTest, PrefixCachingRetainsSlidingLayersAndScalesInFullPagedStorage) {
  for (const char* path : {MODEL_PATH "engine/synthetic-paged",
                           MODEL_PATH "engine/synthetic-paged-scales"}) {
    auto model = CreateModel(GetOrtEnv(), path);
    const size_t full_block_bytes = PagedKeyValueCacheBytesPerBlock(model);
    model->config_->engine.dynamic_batching->prefix_caching = true;
    auto& decoder = model->config_->model.decoder;
    decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
    decoder.sliding_window->window_size = 4;
    decoder.sliding_window->layers = {1};
    decoder.inputs.block_table_windowed = decoder.inputs.block_table;
    model->config_->search.chunk_size.reset();

    auto cache = MakePagedCache(model);
    EXPECT_TRUE(cache->PrefixCachingEnabled());
    EXPECT_EQ(PagedKeyValueCacheBytesPerBlock(model), full_block_bytes);
    EXPECT_EQ(cache->Snapshot().window_blocks.total_blocks, 0u);
    EXPECT_EQ(cache->MaxQueryTokensPerRequest(), 0u);

    auto params = CreateGeneratorParams(*model);
    ModelIO state(*params, *model);
    cache->UpdateState(state, {});
    ASSERT_EQ(state.inputs_.size(), state.outputs_.size() + 2);
    EXPECT_EQ(state.inputs_[state.outputs_.size()], state.inputs_.back());
    size_t allocated_bytes = 0;
    for (auto* value : state.outputs_) {
      const auto info = value->GetTensorTypeAndShapeInfo();
      EXPECT_EQ(info->GetShape()[0], 128);
      allocated_bytes += info->GetElementCount() * Ort::SizeOf(info->GetElementType());
    }
    EXPECT_EQ(allocated_bytes, full_block_bytes * 128);
  }
}

TEST(PagedKeyValueCacheManifestTest, PrefixCachingSharesSlidingKVBeyondRingWrap) {
  for (bool graph_capture : {false, true}) {
    SCOPED_TRACE(graph_capture);
    auto model = LoadSyntheticPagedModel();
    model->config_->engine.dynamic_batching->prefix_caching = true;
    auto& decoder = model->config_->model.decoder;
    decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
    decoder.sliding_window->window_size = 4;
    decoder.sliding_window->layers = {1};
    decoder.inputs.block_table_windowed = decoder.inputs.block_table;
    model->config_->search.chunk_size = 4;
    auto assign_target =
        MakeDoublesEngine(model, /*capacity=*/2, EosToken(*model)).engine;
    if (graph_capture) {
      SetProviderOption(*model->config_, "cuda", "enable_cuda_graph", "1");
    }
    auto cache = MakePagedCache(model);
    EXPECT_EQ(cache->GraphCaptureEnabled(), graph_capture);

    // Twelve positions exceed the eight-slot ring this configuration would otherwise use.
    const std::array<int32_t, 12> prefix{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    auto source = CreateRequestWithPrompt(assign_target, prefix);
    cache->Add(source);
    cache->AppendTokens(source);
    auto params = CreateGeneratorParams(*model);
    ModelIO state(*params, *model);
    cache->UpdateState(state, {source});
    ASSERT_EQ(state.inputs_.size(), 6u);
    EXPECT_EQ(state.inputs_[4], state.inputs_[5]);
    const auto source_snapshot = cache->Snapshot();
    const auto source_blocks = source_snapshot.requests.front().block_ids;
    ASSERT_EQ(source_blocks.size(), 3u);
    for (auto* value : state.outputs_) {
      auto* data = value->GetTensorMutableData<float>();
      for (size_t position = 0; position < prefix.size(); ++position) {
        data[source_blocks[position / 4] * 4 + position % 4] =
            static_cast<float>(prefix[position]);
      }
    }
    cache->SealCommittedBlocks(source.get(), prefix);

    const std::array growth{PagedCacheReservationRequest{source.get(), 16, false}};
    auto advance = cache->Reserve(growth);
    advance.Commit();
    cache->Remove(source);

    std::vector<int32_t> prompt(prefix.begin(), prefix.end());
    prompt.push_back(14);
    auto match = cache->MatchPrefix(prompt, prompt.size() - 1);
    ASSERT_EQ(match.token_count, prefix.size());
    auto first = CreateRequestWithPrompt(assign_target, prompt);
    prompt.back() = 15;
    auto second = CreateRequestWithPrompt(assign_target, prompt);
    const std::array admissions{
        PagedCacheReservationRequest{first.get(), 13, true, 13, &match},
        PagedCacheReservationRequest{second.get(), 13, true, 13, &match}};
    auto reservation = cache->Reserve(admissions);
    cache->UpdateState(state, {first, second}, reservation, 4);
    ASSERT_EQ(state.inputs_[4], state.inputs_[5]);
    const auto* table = state.inputs_[4]->GetTensorData<int32_t>();
    for (size_t block = 0; block < source_blocks.size(); ++block) {
      EXPECT_EQ(table[block], static_cast<int32_t>(source_blocks[block]));
      EXPECT_EQ(table[block + 4], table[block]);
    }
    EXPECT_NE(table[3], table[7]);
    for (auto* value : state.outputs_) {
      const auto* data = value->GetTensorData<float>();
      for (size_t position = 0; position < prefix.size(); ++position) {
        EXPECT_EQ(data[static_cast<size_t>(table[position / 4]) * 4 + position % 4],
                  static_cast<float>(prefix[position]));
      }
    }
    reservation.Commit();
    cache->RecordPrefixAdoptions(reservation);
    EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
    EXPECT_EQ(cache->PrefixMetrics().matched_tokens, 2 * prefix.size());
    cache->Remove(first);
    cache->Remove(second);
  }
}

TEST(PagedKeyValueCacheManifestTest, TargetSlidingWindowRequiresOptInRegardlessOfPhysicalStorage) {
  for (bool window_table : {false, true}) {
    for (const auto enabled : {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}}) {
      SCOPED_TRACE(window_table);
      SCOPED_TRACE(enabled.value_or(false));
      auto model = LoadSyntheticPagedModel();
      auto& decoder = model->config_->model.decoder;
      decoder.sliding_window.emplace();
      decoder.sliding_window->window_size = 4;
      decoder.sliding_window->layers = {1};
      decoder.inputs.block_table_windowed = window_table ? decoder.inputs.block_table : "";
      model->config_->search.chunk_size = 4;
      model->config_->engine.dynamic_batching->prefix_caching = enabled;
      auto cache = MakePagedCache(model);
      EXPECT_EQ(cache->PrefixCachingEnabled(), enabled.value_or(false));
      EXPECT_EQ(cache->Snapshot().window_blocks.total_blocks != 0,
                window_table && !enabled.value_or(false));
    }
  }
}

TEST(PagedKeyValueCacheManifestTest, WindowedDrafterDoesNotOptOutTheTargetPrefixCache) {
  auto model = LoadSyntheticPagedModel();
  model->config_->model.dflash2.filename = "drafter.onnx";
  model->config_->model.dflash2.sliding_window = 8;
  EXPECT_FALSE(model->config_->engine.dynamic_batching->prefix_caching.has_value());
  EXPECT_TRUE(MakePagedCache(model)->PrefixCachingEnabled());
}

TEST(PagedKeyValueCacheManifestTest, OmittedPrefixCachingPreservesAuxiliaryCacheCompatibility) {
  auto model = LoadSyntheticPagedModel();

  PagedKeyValueCache cache(
      model, /*auxiliary_bytes_per_block=*/1,
      /*auxiliary_reserved_memory_bytes=*/0);

  EXPECT_FALSE(cache.PrefixCachingEnabled());
}

TEST(PagedKeyValueCacheManifestTest, SingleBlockPoolKeepsPrefixCachingEnabled) {
  auto model = LoadSyntheticPagedModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.num_blocks = 1;
  EXPECT_TRUE(batching.prefix_caching.value_or(true));

  auto cache = MakePagedCache(model);

  EXPECT_TRUE(cache->PrefixCachingEnabled());
}

TEST(PagedKeyValueCacheManifestTest, PrefixCachingRejectsDsparkAuxiliaryState) {
  for (int window : {0, 8}) {
    for (bool explicit_policy : {false, true}) {
      SCOPED_TRACE(window);
      SCOPED_TRACE(explicit_policy);
      auto model = LoadSyntheticPagedModel();
      auto& batching = *model->config_->engine.dynamic_batching;
      if (explicit_policy) batching.prefix_caching = true;
      model->config_->model.dflash2.filename = "dspark.onnx";
      model->config_->model.dflash2.is_dspark = true;
      model->config_->model.dflash2.sliding_window = window;

      if (explicit_policy) {
        EXPECT_THROW(MakePagedCache(model), std::runtime_error);
      } else {
        EXPECT_FALSE(MakePagedCache(model)->PrefixCachingEnabled());
      }
    }
  }
}

TEST(PagedKeyValueCacheManifestTest, TargetMappedDrafterPreservesTargetStateConstraints) {
  for (bool fixed_state : {false, true}) {
    for (bool mtp : {false, true}) {
      for (bool explicit_policy : {false, true}) {
        SCOPED_TRACE(fixed_state);
        SCOPED_TRACE(mtp);
        SCOPED_TRACE(explicit_policy);
        auto model = fixed_state ? LoadSyntheticCompositeModel() : LoadSyntheticPagedModel();
        if (explicit_policy) model->config_->engine.dynamic_batching->prefix_caching = true;
        model->config_->model.dflash2.filename = "drafter.onnx";
        model->config_->model.dflash2.sliding_window = 0;
        if (mtp) model->config_->model.mtp.filename = "head.onnx";
        if (explicit_policy && (fixed_state || mtp)) {
          EXPECT_THROW(ResolvePrefixCachingEnabled(model, 1), std::runtime_error);
        } else {
          EXPECT_EQ(ResolvePrefixCachingEnabled(model, 1), !fixed_state && !mtp);
        }
      }
    }
  }
}

TEST(PagedKeyValueCacheManifestTest, PrefixCachingSupportsFixedAuxiliaryPool) {
  auto model = LoadSyntheticPagedModel();
  model->config_->engine.dynamic_batching->prefix_caching = true;

  EXPECT_THROW(
      PagedKeyValueCache(
          model, /*auxiliary_bytes_per_block=*/1,
          /*auxiliary_reserved_memory_bytes=*/0),
      std::runtime_error);
  EXPECT_NO_THROW(
      PagedKeyValueCache(
          model, /*auxiliary_bytes_per_block=*/0,
          /*auxiliary_reserved_memory_bytes=*/1));
}

TEST(PagedKeyValueCacheManifestTest, PrefixCachingAllocatesFixedStateCheckpoints) {
  auto model = LoadSyntheticCompositeModel();
  model->config_->engine.dynamic_batching->prefix_caching = true;

  PagedCacheManager manager{model};
  const auto fixed = manager.FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->checkpoint_capacity,
            model->config_->engine.dynamic_batching->max_batch_size);
  EXPECT_EQ(fixed->checkpoint_count, 0u);
}

TEST(PagedKeyValueCacheManifestTest, OptionalDraftCheckpointDoesNotExhaustHybridTargetPool) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 1;
  batching.num_blocks = 4;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  bool enabled = true;
  auto manager = CacheManager::Create(model, /*auxiliary_bytes_per_block=*/0,
                                      /*auxiliary_reserved_memory_bytes=*/0,
                                      4 * block_bytes, &enabled);
  EXPECT_FALSE(enabled);
  EXPECT_EQ(manager->Snapshot().total_blocks, 4u);
  manager.reset();

  batching.snapshot_cache.ram_bytes = 2 * block_bytes;
  manager = CacheManager::Create(model, 0, 0, 2 * block_bytes, &enabled);
  EXPECT_TRUE(enabled);
  EXPECT_EQ(manager->Snapshot().total_blocks, 4u);
}

TEST(PagedKeyValueCacheManifestTest, DraftSnapshotCountIsLimitedByConfigBudgetAndTargetCheckpoints) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 8;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  batching.snapshot_cache.ram_bytes = 2 * block_bytes;
  batching.dflash2_max_snapshots = 1;
  auto count_limited = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(count_limited->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(count_limited->Snapshot().total_blocks, 8u);

  batching.snapshot_cache.ram_bytes = block_bytes;
  batching.dflash2_max_snapshots = 3;
  auto byte_limited = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(byte_limited->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(byte_limited->Snapshot().total_blocks, 8u);

  batching.dflash2_max_snapshots = 0;
  auto count_disabled = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(count_disabled->DraftCheckpointCapacity(), 0u);

  batching.dflash2_max_snapshots = 3;
  batching.snapshot_cache.ram_bytes = 0;
  batching.snapshot_cache.explicitly_set = true;
  auto budgets_disabled = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(budgets_disabled->DraftCheckpointCapacity(), 0u);
  EXPECT_EQ(budgets_disabled->Snapshot().total_blocks, 8u);
}

TEST(PagedKeyValueCacheManifestTest, DraftSnapshotsShareTheNonAuxiliaryReservationBudget) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 8;
  batching.dflash2_max_snapshots = 4;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  const size_t snapshot_bytes = 2 * block_bytes;
  const size_t graph_bytes = 4 * block_bytes;

  auto device_snapshots = CacheManager::Create(
      model, 0, 0, snapshot_bytes, nullptr, graph_bytes);
  EXPECT_EQ(device_snapshots->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(device_snapshots->DraftCheckpointVramBytes(), snapshot_bytes);
  EXPECT_EQ(device_snapshots->Snapshot().total_blocks, 2u);
  device_snapshots.reset();

  batching.snapshot_cache.ram_bytes = 2 * snapshot_bytes;
  auto host_snapshots = CacheManager::Create(
      model, 0, 0, snapshot_bytes, nullptr, graph_bytes);
  EXPECT_EQ(host_snapshots->DraftCheckpointCapacity(), 2u);
  EXPECT_EQ(host_snapshots->DraftCheckpointVramBytes(), 0u);
  EXPECT_EQ(host_snapshots->Snapshot().total_blocks, 4u);
}

TEST(PagedKeyValueCacheManifestTest, LegacySnapshotReservationRequiresNoNewBudgetFields) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 8;
  const size_t snapshot_bytes = 2 * PagedKeyValueCacheBytesPerBlock(model);
  auto legacy = CacheManager::Create(model, 0, 0, snapshot_bytes);
  EXPECT_EQ(legacy->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(legacy->Snapshot().total_blocks, 6u);
  legacy.reset();

  OverlayConfig(*model->config_, R"({"engine":{"dynamic_batching":{"snapshot_cache":{}}}})");
  auto disabled = CacheManager::Create(model, 0, 0, snapshot_bytes);
  EXPECT_EQ(disabled->DraftCheckpointCapacity(), 0u);
  EXPECT_EQ(disabled->Snapshot().total_blocks, 8u);
  disabled.reset();

  OverlayConfig(*model->config_, R"({"engine":{"dynamic_batching":{"snapshot_cache":{"ram_bytes":1048576}}}})");
  auto host = CacheManager::Create(model, 0, 0, snapshot_bytes);
  EXPECT_EQ(host->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(host->Snapshot().total_blocks, 8u);
  host.reset();

  OverlayConfig(*model->config_, R"({"runtime_profiles":[{
    "id":"disable-snapshots","eligibility":{"minimum_total_device_memory_bytes":0},
    "overlay":{"engine":{"dynamic_batching":{"snapshot_cache":{}}}}
  }]})");
  ApplyRuntimeProfile(*model->config_, uint64_t{0});
  auto profile_disabled = CacheManager::Create(model, 0, 0, snapshot_bytes);
  EXPECT_EQ(profile_disabled->DraftCheckpointCapacity(), 0u);
}

TEST(PagedKeyValueCacheManifestTest, SnapshotRuntimeProfileOverridesBaseConfiguration) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 8;
  batching.snapshot_cache.ram_bytes = 4 * PagedKeyValueCacheBytesPerBlock(model);
  batching.dflash2_max_snapshots = 1;
  OverlayConfig(*model->config_, R"({"runtime_profiles":[{
    "id":"snapshot-default","eligibility":{"minimum_total_device_memory_bytes":0},
    "overlay":{"engine":{"dynamic_batching":{"dflash2_max_snapshots":2}}}
  }]})");
  ApplyRuntimeProfile(*model->config_, 32ull * 1024 * 1024 * 1024);
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);

  auto cache = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(cache->DraftCheckpointCapacity(), 2u);
  EXPECT_EQ(cache->Snapshot().total_blocks, 8u);
  EXPECT_EQ(model->config_->engine.dynamic_batching->dflash2_max_snapshots, 2u);
}

TEST(PagedKeyValueCacheManifestTest, SnapshotRuntimeProfileHonorsBudgetAndTargetCapacity) {
  auto model = LoadSyntheticCompositeModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 8;
  batching.snapshot_cache.ram_bytes = 4 * PagedKeyValueCacheBytesPerBlock(model);
  batching.dflash2_max_snapshots = 0;
  OverlayConfig(*model->config_, R"({"runtime_profiles":[{
    "id":"large-snapshot-pool","eligibility":{"minimum_total_device_memory_bytes":0},
    "overlay":{"engine":{"dynamic_batching":{"dflash2_max_snapshots":100}}}
  }]})");
  ApplyRuntimeProfile(*model->config_, 32ull * 1024 * 1024 * 1024);
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  auto target_limited = CacheManager::Create(model, 0, 0, block_bytes);
  EXPECT_EQ(target_limited->DraftCheckpointCapacity(), 4u);
  EXPECT_EQ(target_limited->Snapshot().total_blocks, 8u);

  batching.snapshot_cache.ram_bytes = 6 * block_bytes;
  auto budget_limited = CacheManager::Create(model, 0, 0, 3 * block_bytes);
  EXPECT_EQ(budget_limited->DraftCheckpointCapacity(), 2u);
  EXPECT_EQ(budget_limited->Snapshot().total_blocks, 8u);
  EXPECT_EQ(model->config_->engine.dynamic_batching->dflash2_max_snapshots, 100u);
}

TEST(PagedKeyValueCacheManifestTest, EngineConstructionAppliesSnapshotConfigurationToCacheAndDrafter) {
  auto model = LoadSyntheticCompositeModel();
  model->config_->engine.dynamic_batching->prefix_caching = true;
  model->config_->engine.dynamic_batching->snapshot_cache.ram_bytes = 1024 * 1024;
  auto& draft = model->config_->model.dflash2;
  draft.filename = (fs::path{".."} / "synthetic-dspark" / "dflash2-fp16-aux.onnx").string();
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.mask_token_id = 31;
  draft.sliding_window = 8;
  draft.main_aux_hidden_states = "hidden_states";

  auto defaults = Engine::CreateDependencies(model);
  ASSERT_NE(defaults.dflash2_drafter, nullptr);
  EXPECT_EQ(defaults.cache_manager->DraftCheckpointCapacity(), 1u);

  OverlayConfig(*model->config_, R"({"engine":{"dynamic_batching":{"dflash2_max_snapshots":3}}})");
  auto larger = Engine::CreateDependencies(model);
  ASSERT_NE(larger.dflash2_drafter, nullptr);
  EXPECT_EQ(larger.cache_manager->DraftCheckpointCapacity(), 3u);

  OverlayConfig(*model->config_, R"({"engine":{"dynamic_batching":{"dflash2_max_snapshots":0}}})");
  auto disabled = Engine::CreateDependencies(model);
  ASSERT_NE(disabled.dflash2_drafter, nullptr);
  EXPECT_EQ(disabled.cache_manager->DraftCheckpointCapacity(), 0u);

  EXPECT_EQ(larger.cache_manager->DraftCheckpointCapacity(), 3u);
  EXPECT_EQ(defaults.cache_manager->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(model->config_->engine.dynamic_batching->dflash2_max_snapshots, 0u);
}

class Dflash2SnapshotEngineTest : public ::testing::TestWithParam<size_t> {
 protected:
  static std::shared_ptr<Model> LoadModel(bool with_drafter) {
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
    config->search.chunk_size = 4;
    config->model.decoder.filename = "decoder-per-token.onnx";
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    if (with_drafter) {
      model->config_->engine.dynamic_batching->prefix_caching = true;
      model->config_->engine.dynamic_batching->snapshot_cache.ram_bytes = 1024 * 1024;
      auto& draft = model->config_->model.dflash2;
      draft.filename = (fs::path{".."} / "synthetic-dspark" / "dflash2-fp16-aux.onnx").string();
      draft.num_hidden_layers = 1;
      draft.num_key_value_heads = 1;
      draft.head_size = 1;
      draft.block_size = 4;
      draft.num_draft_tokens = 3;
      draft.selector_top_k = 2;
      draft.mask_token_id = 31;
      draft.sliding_window = 8;
      draft.main_aux_hidden_states = "hidden_states";
    } else {
      model->config_->engine.dynamic_batching->prefix_caching = false;
    }
    return model;
  }

  static std::shared_ptr<Request> Submit(
      const std::shared_ptr<Engine>& engine, std::span<const int32_t> prompt) {
    auto request = engine->CreateRequest();
    request->BeginTurn(prompt, /*max_generated_tokens=*/6);
    return request;
  }

  static void Drain(
      Engine& engine, const std::vector<std::shared_ptr<Request>>& requests,
      std::vector<std::vector<int32_t>>& outputs,
      std::vector<GenerationFinishReason>& reasons) {
    outputs.resize(requests.size());
    reasons.resize(requests.size(), GenerationFinishReason::None);
    std::array<EngineEvent, 32> events;
    size_t steps = 0;
    while (engine.HasPendingRequests()) {
      ASSERT_LT(++steps, 1000u) << "Requests stopped making progress.";
      const size_t count = engine.Run(events);
      for (size_t i = 0; i < count; ++i) {
        const auto& event = events[i];
        if (event.flags & EngineEventFlagFailed) {
          ASSERT_NO_THROW(engine.Run(events));
        }
        ASSERT_EQ(event.flags & EngineEventFlagFailed, 0u);
        const auto found = std::find(requests.begin(), requests.end(), event.request);
        ASSERT_NE(found, requests.end());
        const size_t index = static_cast<size_t>(found - requests.begin());
        if (event.flags & EngineEventFlagToken) {
          outputs[index].push_back(event.token);
        }
        if (event.flags & EngineEventFlagTurnFinished) {
          reasons[index] = event.finish_reason;
        }
      }
    }
    for (const auto reason : reasons) {
      EXPECT_NE(reason, GenerationFinishReason::None);
    }
  }
};

TEST_P(Dflash2SnapshotEngineTest, ReusesMultiplePromptsWithFullLeasedPoolAndCancellation) {
  const size_t limit = GetParam();
  const std::array<std::array<int32_t, 5>, 5> prompts{
      std::array<int32_t, 5>{5, 9, 13, 7, 8}, {7, 2, 20, 4, 6}, {3, 8, 2, 15, 6}, {11, 12, 13, 14, 15}, {17, 6, 18, 3, 9}};
  auto baseline = std::make_shared<Engine>(LoadModel(false));
  std::array<std::vector<int32_t>, prompts.size()> expected;
  for (size_t i = 0; i < prompts.size(); ++i) {
    auto request = Submit(baseline, prompts[i]);
    std::vector<std::vector<int32_t>> outputs;
    std::vector<GenerationFinishReason> reasons;
    Drain(*baseline, {request}, outputs, reasons);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_FALSE(outputs[0].empty());
    expected[i] = outputs[0];
    request->Close();
  }

  auto model = LoadModel(true);
  OverlayConfig(*model->config_, R"({"engine":{"dynamic_batching":{"dflash2_max_snapshots":)" +
                                     std::to_string(limit) + "}}}");
  auto dependencies = Engine::CreateDependencies(model);
  auto cache = dependencies.cache_manager;
  auto* drafter = dependencies.dflash2_drafter.get();
  ASSERT_NE(drafter, nullptr);
  ASSERT_EQ(cache->DraftCheckpointCapacity(), limit);
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  ASSERT_GT(engine->MaxDraftTokensPerStep(), 0u);
  const size_t warm_count = std::max(size_t{1}, limit);
  for (size_t i = 0; i < warm_count; ++i) {
    auto request = Submit(engine, prompts[i]);
    std::vector<std::vector<int32_t>> outputs;
    std::vector<GenerationFinishReason> reasons;
    Drain(*engine, {request}, outputs, reasons);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(outputs[0], expected[i]);
    request->Close();
  }

  std::vector<std::shared_ptr<Request>> requests;
  std::vector<std::shared_ptr<const PrefixCacheMatch>> leases;
  for (size_t i = 0; i < warm_count; ++i) {
    requests.push_back(Submit(engine, prompts[i]));
    auto match = cache->MatchPrefix(*requests.back());
    ASSERT_NE(match, nullptr);
    ASSERT_EQ(match->token_count, 4u);
    ASSERT_NE(match->fixed_state_checkpoint, nullptr);
    EXPECT_EQ(match->draft_checkpoint != nullptr, limit != 0);
    leases.push_back(std::move(match));
  }
  const size_t overflow_index = std::max(size_t{2}, warm_count);
  requests.push_back(Submit(engine, prompts[overflow_index]));
  std::vector<std::vector<int32_t>> outputs;
  std::vector<GenerationFinishReason> reasons;
  Drain(*engine, requests, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  for (size_t i = 0; i < warm_count; ++i) {
    EXPECT_EQ(outputs[i], expected[i]);
    const auto match = cache->MatchPrefix(*requests[i]);
    ASSERT_NE(match, nullptr);
    EXPECT_EQ(match->draft_checkpoint, leases[i]->draft_checkpoint);
    EXPECT_EQ(requests[i]->TurnCachedPromptTokens(), 4u);
  }
  EXPECT_EQ(outputs.back(), expected[overflow_index]);
  {
    const auto match = cache->MatchPrefix(*requests.back());
    ASSERT_NE(match, nullptr);
    EXPECT_EQ(match->token_count, 4u);
    EXPECT_EQ(match->draft_checkpoint, nullptr);
  }
  leases.clear();
  for (const auto& request : requests) {
    request->Close();
  }

  auto replacement = Submit(engine, prompts.back());
  outputs.clear();
  reasons.clear();
  Drain(*engine, {replacement}, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(outputs[0], expected.back());
  {
    const auto match = cache->MatchPrefix(*replacement);
    ASSERT_NE(match, nullptr);
    EXPECT_EQ(match->draft_checkpoint != nullptr, limit != 0);
  }
  replacement->Close();

  const std::array<int32_t, 9> cancel_prompt{21, 22, 23, 24, 25, 26, 27, 28, 29};
  auto cancel_reference = Submit(baseline, cancel_prompt);
  outputs.clear();
  reasons.clear();
  Drain(*baseline, {cancel_reference}, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  const auto expected_after_cancel = outputs[0];
  cancel_reference->Close();
  auto canceled = Submit(engine, cancel_prompt);
  std::array<EngineEvent, 32> events;
  EXPECT_EQ(engine->Run(events), 0u);
  ASSERT_EQ(canceled->ProcessedSequenceLength(), 4);
  auto canceled_match = cache->MatchPrefix(*canceled);
  ASSERT_NE(canceled_match, nullptr);
  EXPECT_EQ(canceled_match->token_count, 4u);
  EXPECT_EQ(canceled_match->draft_checkpoint != nullptr, limit != 0);
  ASSERT_TRUE(canceled->Cancel(canceled->CurrentTurnId()));
  outputs.clear();
  reasons.clear();
  Drain(*engine, {canceled}, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(reasons[0], GenerationFinishReason::Canceled);
  EXPECT_TRUE(outputs[0].empty());
  canceled->Close();

  auto canceled_replay = Submit(engine, cancel_prompt);
  outputs.clear();
  reasons.clear();
  Drain(*engine, {canceled_replay}, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(outputs[0], expected_after_cancel);
  EXPECT_EQ(canceled_replay->TurnCachedPromptTokens(), 4u);
  canceled_match.reset();
  canceled_replay->Close();

  auto after_cancel = Submit(engine, prompts.back());
  outputs.clear();
  reasons.clear();
  Drain(*engine, {after_cancel}, outputs, reasons);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(outputs[0], expected.back());
  EXPECT_EQ(after_cancel->TurnCachedPromptTokens(), 4u);
  after_cancel->Close();
  EXPECT_FALSE(engine->HasPendingRequests());
  EXPECT_EQ(cache->ResidentRequestCount(), 0u);
  EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_GT(stats.draft_forward_passes, 0u);
  EXPECT_GT(stats.draft_tokens_proposed, 0u);
  EXPECT_EQ(stats.dflash2_failures, 0u);
}

INSTANTIATE_TEST_SUITE_P(SnapshotLimits, Dflash2SnapshotEngineTest, ::testing::Values(0u, 1u, 2u, 3u));

TEST_F(Dflash2SnapshotEngineTest, SkipsDeadWindowedPrefillChunksWithoutPrefixCaching) {
  // sliding_window=8 and block_size=4 give context_window=12, and every step prefills 4 tokens.
  // A 20-token prompt skips [0, 4) and [4, 8), which end at window_start = 8. An 18-token prompt
  // skips [0, 4) and trims [4, 8) to the window tail [6, 8).
  struct Case {
    size_t prompt_length;
    size_t skipped_chunks;
  };
  const std::array<int32_t, 20> tokens{
      5, 9, 13, 7, 8, 7, 2, 20, 4, 6, 3, 8, 2, 15, 6, 11, 12, 13, 14, 15};
  for (const Case c : {Case{20, 2}, Case{18, 1}}) {
    SCOPED_TRACE(c.prompt_length);
    const std::span<const int32_t> prompt{tokens.data(), c.prompt_length};
    // Drafter prefix checkpoints need every prefill row, so a prefix-caching run is the reference
    // that ingests every chunk.
    auto run = [&](bool prefix_caching, std::vector<int32_t>& output, SpeculativeStats& stats) {
      auto model = LoadModel(true);
      model->config_->engine.dynamic_batching->prefix_caching = prefix_caching;
      model->config_->engine.dynamic_batching->max_scheduled_tokens = 4;
      auto dependencies = Engine::CreateDependencies(model);
      ASSERT_NE(dependencies.dflash2_drafter, nullptr);
      ASSERT_EQ(dependencies.dflash2_drafter->ContextWindow(), 12u);
      ASSERT_EQ(dependencies.dflash2_prefix_checkpoints_enabled, prefix_caching);
      auto* drafter = dependencies.dflash2_drafter.get();
      auto engine = std::make_shared<Engine>(model, std::move(dependencies));
      auto request = Submit(engine, prompt);
      if (!prefix_caching) {
        std::array<EngineEvent, 32> events;
        for (size_t chunk = 0; chunk < c.skipped_chunks; ++chunk) {
          EXPECT_EQ(engine->Run(events), 0u);
          EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 0u);
        }
      }
      std::vector<std::vector<int32_t>> outputs;
      std::vector<GenerationFinishReason> reasons;
      Drain(*engine, {request}, outputs, reasons);
      ASSERT_FALSE(HasFatalFailure());
      output = outputs[0];
      stats = engine->GetSpeculativeStats();
      EXPECT_EQ(drafter->AdmissionMisses(), 0u);
      request->Close();
    };

    std::vector<int32_t> reference_output;
    SpeculativeStats reference;
    run(/*prefix_caching=*/true, reference_output, reference);
    ASSERT_FALSE(HasFatalFailure());
    std::vector<int32_t> output;
    SpeculativeStats stats;
    run(/*prefix_caching=*/false, output, stats);
    ASSERT_FALSE(HasFatalFailure());

    ASSERT_FALSE(output.empty());
    EXPECT_EQ(output, reference_output);
    // The drafter still holds the whole window it reads, so it proposes exactly as the reference
    // does, from the first decode step on; only the skipped chunks' forward passes disappear.
    EXPECT_GT(stats.draft_tokens_proposed, 0u);
    EXPECT_EQ(stats.draft_tokens_proposed, reference.draft_tokens_proposed);
    EXPECT_EQ(stats.draft_tokens_accepted, reference.draft_tokens_accepted);
    EXPECT_EQ(stats.draft_forward_passes + c.skipped_chunks, reference.draft_forward_passes);
    EXPECT_EQ(stats.dflash2_failures, 0u);
  }
}

class Dflash2MappedPrefixTestBase : public ::testing::Test {
 protected:
  static std::shared_ptr<Model> LoadModel(bool windowed) {
    auto model = LoadSyntheticPagedPerTokenModel();
    model->config_->search.chunk_size = 4;
    auto& batching = *model->config_->engine.dynamic_batching;
    batching.prefix_caching = true;
    batching.max_batch_size = 64;
    batching.max_snapshots = 1;
    batching.dflash2_max_snapshots = 1;
    batching.snapshot_cache.ram_bytes = 1024 * 1024;
    if (windowed) {
      auto& decoder = model->config_->model.decoder;
      decoder.sliding_window.emplace();
      decoder.sliding_window->window_size = 4;
      decoder.sliding_window->layers = {4};
      decoder.inputs.block_table_windowed = decoder.inputs.block_table;
    }
    auto& draft = model->config_->model.dflash2;
    draft.filename = (fs::path{".."} / "synthetic-dspark" / "dflash2-fp16-aux.onnx").string();
    draft.num_hidden_layers = 1;
    draft.num_key_value_heads = 1;
    draft.head_size = 1;
    draft.block_size = 4;
    draft.num_draft_tokens = 3;
    draft.selector_top_k = 2;
    draft.mask_token_id = 31;
    draft.sliding_window = 0;
    draft.main_aux_hidden_states = "hidden_states";
    // Both fixture cache inputs have 128 blocks, including the two-block window rings.
    const size_t primary_bytes = PagedKeyValueCacheBytesPerBlock(model);
    const size_t draft_bytes = Dflash2Drafter::BytesPerBlock(
        *model->config_, batching.block_size, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const size_t reserved = Dflash2Drafter::FullAttentionReservedBytes(
        batching.block_size, draft.block_size, batching.max_batch_size, draft_bytes);
    batching.num_blocks = (128 * (primary_bytes + draft_bytes) + reserved) / primary_bytes;
    return model;
  }

  static void Drain(Engine& engine, const std::shared_ptr<Request>& request,
                    std::vector<int32_t>* output = nullptr) {
    std::array<EngineEvent, 16> events;
    size_t steps = 0;
    while (engine.HasPendingRequests()) {
      ASSERT_LT(++steps, 100u);
      const size_t count = engine.Run(events);
      for (size_t i = 0; i < count; ++i) {
        if (events[i].flags & EngineEventFlagFailed) {
          ASSERT_NO_THROW(engine.Run(events));
        }
        ASSERT_EQ(events[i].flags & EngineEventFlagFailed, 0u);
        if (output && (events[i].flags & EngineEventFlagToken)) {
          output->push_back(events[i].token);
        }
      }
    }
    EXPECT_TRUE(request->IsTurnComplete());
  }
};

class Dflash2MappedPrefixTest : public Dflash2MappedPrefixTestBase,
                                public ::testing::WithParamInterface<bool> {
 protected:
  std::shared_ptr<Model> LoadModel() const {
    return Dflash2MappedPrefixTestBase::LoadModel(GetParam());
  }
};

TEST_F(Dflash2MappedPrefixTestBase, DiskReadFailureRollsBackPairedAdoptionAndReplansFreshPrefill) {
  for (const int failure_case : {0, 1, 2}) {
    SCOPED_TRACE(failure_case);
    const bool partial_read = failure_case == 1;
    const bool device_failure = failure_case == 2;
    struct SnapshotDirectory {
      std::filesystem::path path{std::filesystem::temp_directory_path() /
                                 ("oga-paired-read-failure-" + std::to_string(std::random_device{}()))};
      SnapshotDirectory() {
        if (!std::filesystem::create_directory(path))
          throw std::runtime_error("Unable to create snapshot test directory.");
      }
      ~SnapshotDirectory() {
        std::error_code error;
        std::filesystem::remove(path, error);
      }
    } directory;
    CountingCudaDevice fence{DeviceType::CPU};
    auto model = LoadModel(true);
    auto& storage = model->config_->engine.dynamic_batching->snapshot_cache;
    storage.ram_bytes = 0;
    storage.disk_bytes = 1024 * 1024;
    storage.directory = directory.path.string();
    auto dependencies = Engine::CreateDependencies(model);
    auto cache = dependencies.cache_manager;
    auto engine = std::make_shared<Engine>(model, std::move(dependencies));
    const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};
    auto warm = engine->CreateRequest();
    warm->BeginTurn(std::span<const int32_t>{prompt}.first(4), 1);
    Drain(*engine, warm);
    ASSERT_FALSE(HasFatalFailure());
    warm->Close();

    auto replay = engine->CreateRequest();
    replay->BeginTurn(prompt, 3);
    auto second = engine->CreateRequest();
    second->BeginTurn(prompt, 3);
    const auto match = cache->MatchPrefix(*replay);
    ASSERT_NE(match, nullptr);
    ASSERT_NE(match->target_window_checkpoint, nullptr);
    const auto& checkpoint = match->target_window_checkpoint;
    ASSERT_EQ(checkpoint->tier, PrefixSnapshotCache::Tier::Disk);
    ASSERT_GT(checkpoint->shapes.size(), 1u);
    const auto payload = std::filesystem::directory_iterator(directory.path)->path() / "payload";
    std::filesystem::resize_file(
        payload, partial_read ? static_cast<uintmax_t>(checkpoint->shapes.front().front()) : 0);
    const auto before = cache->Snapshot();
    std::array<EngineEvent, 16> events;
    if (device_failure) {
      auto* device = model->p_device_kvcache_;
      fence.state->fail_synchronize = true;
      model->p_device_kvcache_ = &fence;
      size_t count = 0;
      ASSERT_NO_THROW(count = engine->Run(events));
      model->p_device_kvcache_ = device;
      ASSERT_GT(count, 0u);
      EXPECT_NE(events[0].flags & EngineEventFlagFailed, 0u);
      EXPECT_GT(fence.state->synchronize_calls, 0u);
      EXPECT_THROW(engine->Run(events), EngineStepError);
      EXPECT_EQ(checkpoint->state, PrefixSnapshotCache::State::Resident);
      EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
      continue;
    }
    EXPECT_EQ(engine->Run(events), 0u);
    EXPECT_TRUE(engine->HasPendingRequests());
    EXPECT_EQ(checkpoint->state, PrefixSnapshotCache::State::Evicted);
    EXPECT_FALSE(match->draft_checkpoint->IsResident());
    EXPECT_EQ(cache->MatchPrefix(*replay), nullptr);
    for (const auto& request : {replay, second}) {
      EXPECT_EQ(request->ProcessedSequenceLength(), 0);
      EXPECT_EQ(request->TurnCachedPromptTokens(), 0u);
      EXPECT_FALSE(cache->IsResident(request));
    }
    const auto after = cache->Snapshot();
    EXPECT_EQ(after.free_blocks, before.free_blocks);
    EXPECT_EQ(after.window_blocks.free_blocks, before.window_blocks.free_blocks);
    EXPECT_TRUE(after.transaction_reserved_block_ids.empty());
    EXPECT_TRUE(after.transaction_adopted_block_ids.empty());
    EXPECT_TRUE(after.window_blocks.transaction_reserved_block_ids.empty());
    EXPECT_TRUE(ValidateCacheInvariants(after).empty());

    auto cold_model = LoadModel(true);
    cold_model->config_->engine.dynamic_batching->prefix_caching = false;
    auto cold_engine = std::make_shared<Engine>(cold_model);
    auto cold = cold_engine->CreateRequest();
    cold->BeginTurn(prompt, 3);
    std::vector<int32_t> expected;
    Drain(*cold_engine, cold, &expected);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_FALSE(expected.empty());
    cold->Close();

    std::array<std::vector<int32_t>, 2> outputs;
    size_t steps = 0;
    while (engine->HasPendingRequests()) {
      ASSERT_LT(++steps, 100u);
      const size_t count = engine->Run(events);
      for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(events[i].flags & EngineEventFlagFailed, 0u);
        if (events[i].flags & EngineEventFlagToken) {
          outputs[events[i].request == replay ? 0 : 1].push_back(events[i].token);
        }
      }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      EXPECT_EQ(outputs[i], expected);
    }
    for (const auto& request : {replay, second}) {
      EXPECT_TRUE(request->IsTurnComplete());
      EXPECT_EQ(request->TurnCachedPromptTokens(), 0u);
      request->Close();
    }
    auto unrelated = engine->CreateRequest();
    const std::array<int32_t, 5> other_prompt{7, 8, 9, 10, 11};
    unrelated->BeginTurn(other_prompt, 3);
    cold = cold_engine->CreateRequest();
    cold->BeginTurn(other_prompt, 3);
    std::vector<int32_t> actual;
    expected.clear();
    Drain(*engine, unrelated, &actual);
    Drain(*cold_engine, cold, &expected);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(actual, expected);
    unrelated->Close();
    cold->Close();
    EXPECT_EQ(engine->GetSpeculativeStats().dflash2_failures, 0u);
    EXPECT_EQ(engine->GetSpeculativeStats().dflash2_disables, 0u);
    EXPECT_EQ(cache->ResidentRequestCount(), 0u);
    EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
  }
}

TEST_P(Dflash2MappedPrefixTest, DisabledStorageConstructsAndDecodesWithoutPairedReuse) {
  for (const auto* policy : {
           R"({"snapshot_cache":{}})",
           R"({"snapshot_cache":{"vram_bytes":0,"ram_bytes":0,"disk_bytes":0}})",
           R"({"dflash2_max_snapshots":0})",
           R"({"max_snapshots":0})"}) {
    SCOPED_TRACE(policy);
    auto model = LoadModel();
    OverlayConfig(*model->config_, std::string{R"({"engine":{"dynamic_batching":)"} + policy + "}}");
    auto dependencies = Engine::CreateDependencies(model);
    EXPECT_FALSE(dependencies.cache_manager->PrefixCachingEnabled());
    EXPECT_FALSE(dependencies.dflash2_prefix_checkpoints_enabled);
    auto engine = std::make_shared<Engine>(model, std::move(dependencies));
    auto request = engine->CreateRequest();
    request->BeginTurn(std::array<int32_t, 4>{2, 3, 4, 5}, 2);
    Drain(*engine, request);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(engine->GetSpeculativeStats().dflash2_failures, 0u);
    EXPECT_GT(engine->GetSpeculativeStats().draft_forward_passes, 0u);
    request->Close();
  }
}

TEST_P(Dflash2MappedPrefixTest, PublishesFirstTerminalBoundaryAndRetainsUsefulEarlierWindow) {
  for (const auto& [prompt_length, snapshot_count] :
       {std::pair<size_t, size_t>{4, 1}, {8, 1}, {4, 2}, {8, 2}}) {
    SCOPED_TRACE(prompt_length);
    SCOPED_TRACE(snapshot_count);
    auto model = LoadModel();
    model->config_->engine.dynamic_batching->max_snapshots = snapshot_count;
    model->config_->engine.dynamic_batching->dflash2_max_snapshots = snapshot_count;
    auto dependencies = Engine::CreateDependencies(model);
    auto cache = dependencies.cache_manager;
    auto engine = std::make_shared<Engine>(model, std::move(dependencies));
    const std::array<int32_t, 9> tokens{2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto first = engine->CreateRequest();
    first->BeginTurn(std::span<const int32_t>{tokens}.first(prompt_length), 1);
    Drain(*engine, first);
    ASSERT_FALSE(HasFatalFailure());
    first->Close();
    auto extension = engine->CreateRequest();
    extension->BeginTurn(std::span<const int32_t>{tokens}.first(prompt_length + 1), 1);
    const size_t expected = GetParam() && prompt_length == 8 && snapshot_count == 1 ? 4 : prompt_length;
    {
      const auto match = cache->MatchPrefix(*extension);
      ASSERT_NE(match, nullptr);
      EXPECT_EQ(match->token_count, expected);
      ASSERT_NE(match->draft_checkpoint, nullptr);
      EXPECT_EQ(match->target_window_checkpoint != nullptr, GetParam());
    }
    std::vector<int32_t> actual;
    Drain(*engine, extension, &actual);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(extension->TurnCachedPromptTokens(), expected);
    auto cold_model = LoadModel();
    cold_model->config_->engine.dynamic_batching->prefix_caching = false;
    auto cold_engine = std::make_shared<Engine>(cold_model);
    auto cold = cold_engine->CreateRequest();
    cold->BeginTurn(std::span<const int32_t>{tokens}.first(prompt_length + 1), 1);
    std::vector<int32_t> reference;
    Drain(*cold_engine, cold, &reference);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_FALSE(reference.empty());
    EXPECT_EQ(actual, reference);
    cold->Close();
    EXPECT_EQ(engine->GetSpeculativeStats().dflash2_failures, 0u);
    extension->Close();
    EXPECT_EQ(cache->ResidentRequestCount(), 0u);
    EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
  }
}

TEST_P(Dflash2MappedPrefixTest, RecoverySkipsResidentContextAndDraftsFreshRequests) {
  auto model = LoadModel();
  auto dependencies = Engine::CreateDependencies(model);
  auto cache = dependencies.cache_manager;
  auto* drafter = dependencies.dflash2_drafter.get();
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto resident = engine->CreateRequest();
  resident->BeginTurn(prompt, 4);
  std::array<EngineEvent, 16> events;
  EXPECT_EQ(engine->Run(events), 0u);
  ASSERT_EQ(resident->ProcessedSequenceLength(), 4);
  auto checkpoint = cache->MatchPrefix(*resident);
  ASSERT_NE(checkpoint, nullptr);
  ASSERT_NE(checkpoint->draft_checkpoint, nullptr);
  drafter->ReleaseAll();
  EXPECT_FALSE(checkpoint->draft_checkpoint->IsResident());
  EXPECT_EQ(cache->MatchPrefix(*resident), nullptr);
  Drain(*engine, resident);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_GT(drafter->AdmissionMisses(), 0u);
  resident->Close();
  checkpoint.reset();
  const auto before = engine->GetSpeculativeStats();
  auto fresh = engine->CreateRequest();
  fresh->BeginTurn(prompt, 4);
  Drain(*engine, fresh);
  ASSERT_FALSE(HasFatalFailure());
  const auto after = engine->GetSpeculativeStats();
  EXPECT_GT(after.draft_forward_passes, before.draft_forward_passes);
  EXPECT_GT(after.draft_tokens_proposed, before.draft_tokens_proposed);
  EXPECT_EQ(after.dflash2_failures, 0u);
  EXPECT_EQ(after.dflash2_disables, 0u);
  fresh->Close();
  EXPECT_TRUE(ValidateCacheInvariants(cache->Snapshot()).empty());
}

INSTANTIATE_TEST_SUITE_P(FullAndWindowedTargets, Dflash2MappedPrefixTest, ::testing::Bool());

TEST(PagedKeyValueCacheManifestTest, RejectsSlidingWindowLayersOutsidePagedGroup) {
  auto model = LoadSyntheticPagedModel();
  auto& decoder = model->config_->model.decoder;
  decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
  decoder.sliding_window->window_size = 4;
  decoder.sliding_window->layers = {0};
  decoder.inputs.block_table_windowed = decoder.inputs.block_table;
  model->config_->search.chunk_size = 4;

  EXPECT_THROW(
      {
        try {
          auto cache = MakePagedCache(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find(
                  "Every sliding-window layer must belong to the paged_kv decoder state group"),
              std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, RejectsMultiplePagedGroups) {
  auto model = LoadSyntheticPagedModel();
  auto& groups = *model->config_->model.decoder.state_groups;
  auto second_paged_group = groups.front();
  groups.front().layer_ids = {1};
  second_paged_group.layer_ids = {4};
  groups.push_back(std::move(second_paged_group));

  EXPECT_THROW(
      {
        try {
          auto manager = CacheManager::Create(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find(
                  "requires exactly one paged_kv decoder state group"),
              std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, RejectsFixedStateGroupsAbsentFromSession) {
  // Fixed decoder state groups are now supported (the composite manager owns a FixedStatePool), but
  // their bindings still have to resolve to real session inputs and outputs. The synthetic-paged
  // session has no such tensors, so pool construction rejects the group at session validation.
  auto model = LoadSyntheticPagedModel();
  Config::Model::Decoder::StateGroup fixed_group;
  fixed_group.kind = Config::Model::Decoder::StateGroupKind::FixedConv;
  fixed_group.layer_ids = {0};
  model->config_->model.decoder.state_groups->push_back(std::move(fixed_group));

  EXPECT_THROW(
      {
        try {
          PagedCacheManager manager{model};
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find("was not found"),
              std::string::npos)
              << error.what();
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, PublicEngineAcceptsPackedFixedState) {
  auto model = LoadSyntheticCompositeModel();

  EXPECT_NO_THROW({
    auto engine = std::make_shared<Engine>(model);
  });
}

TEST(PagedKeyValueCacheManifestTest, RejectsFixedStateWithStaticBatching) {
  auto model = LoadSyntheticCompositeModel();
  model->config_->engine.dynamic_batching.reset();
  EXPECT_THROW(
      {
        try {
          auto manager = CacheManager::Create(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find("require engine.dynamic_batching"),
              std::string::npos)
              << error.what();
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, LegacyCompositeEntryPointsRejectBeforeDivergence) {
  auto model = LoadSyntheticCompositeModel();
  PagedCacheManager manager{model};
  auto owner = MakeDoublesEngine(
                   model, /*capacity=*/1, EosToken(*model))
                   .engine;
  const std::array<int32_t, 3> prompt{2, 3, 4};
  auto request = CreateRequestWithPrompt(owner, prompt);

  EXPECT_THROW(manager.Allocate({request}), std::logic_error);
  EXPECT_THROW(manager.Step(), std::logic_error);
  EXPECT_FALSE(manager.IsResident(request));
  EXPECT_EQ(manager.ResidentRequestCount(), 0u);
}

TEST(PagedKeyValueCacheManifestTest, RejectsMalformedPagedGroup) {
  auto model = LoadSyntheticPagedModel();
  model->config_->model.decoder.state_groups->front().layer_ids.clear();

  EXPECT_THROW(
      {
        try {
          auto cache = MakePagedCache(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find("requires a non-empty paged_kv decoder state group"),
              std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, RejectsEmptyLegacyPagedGroup) {
  auto model = LoadDummyDecoderModel();
  model->config_->model.decoder.num_hidden_layers = 0;
  model->config_->engine.dynamic_batching = Config::Engine::DynamicBatching{};
  model->config_->engine.dynamic_batching->block_size = 4;
  model->config_->engine.dynamic_batching->num_blocks = 3;

  EXPECT_THROW(
      {
        try {
          auto cache = MakePagedCache(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(
              std::string{error.what()}.find("at least one paged_kv decoder layer"),
              std::string::npos);
          throw;
        }
      },
      std::runtime_error);
}

TEST(PagedKeyValueCacheManifestTest, DraftersInheritTheTargetPrefixCachingPolicy) {
  for (int window : {0, 8}) {
    for (auto enabled : {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}}) {
      SCOPED_TRACE(window);
      SCOPED_TRACE(enabled.has_value() ? (enabled.value() ? "enabled" : "disabled") : "default");
      auto model = LoadSyntheticPagedModel();
      model->config_->model.dflash2.filename = "drafter.onnx";
      model->config_->model.dflash2.sliding_window = window;
      model->config_->engine.dynamic_batching->prefix_caching = enabled;
      PagedKeyValueCache cache{model, /*auxiliary_bytes_per_block=*/window == 0 ? 1u : 0u};
      EXPECT_EQ(cache.PrefixCachingEnabled(), enabled.value_or(true));
    }
  }
}

TEST(PagedKeyValueCacheManifestTest, MappedDflashMetadataDoesNotReserveSnapshotVram) {
  auto model = LoadSyntheticPagedModel();
  model->config_->model.dflash2.filename = "drafter.onnx";
  model->config_->model.dflash2.sliding_window = 0;
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.num_blocks = 8;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  auto reference = CacheManager::Create(model, block_bytes);
  const size_t target_blocks = reference->Snapshot().total_blocks;
  ASSERT_GT(target_blocks, 0u);
  reference.reset();
  batching.snapshot_cache.vram_bytes = std::numeric_limits<size_t>::max();
  auto cache = CacheManager::Create(model, block_bytes);
  EXPECT_TRUE(cache->PrefixCachingEnabled());
  EXPECT_EQ(cache->DraftCheckpointVramBytes(), 0u);
  EXPECT_EQ(cache->Snapshot().total_blocks, target_blocks);
}

TEST(PagedKeyValueCacheManifestTest, MappedDflashReservesOnlyWholeWindowSnapshotsWithinCountLimits) {
  CountingCudaDevice device;
  auto model = LoadSyntheticPagedModel();
  struct RestoreDevice {
    ~RestoreDevice() { model.p_device_kvcache_ = original; }
    Model& model;
    DeviceInterface* original;
  } restore{*model, std::exchange(model->p_device_kvcache_, &device)};
  model->config_->model.dflash2.filename = "drafter.onnx";
  model->config_->model.dflash2.sliding_window = 0;
  auto& decoder = model->config_->model.decoder;
  decoder.sliding_window.emplace();
  decoder.sliding_window->window_size = 4;
  decoder.sliding_window->layers = {4};
  decoder.inputs.block_table_windowed = decoder.inputs.block_table;
  model->config_->search.chunk_size = 4;
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 2;
  batching.dflash2_max_snapshots = 3;
  const size_t bytes = PagedWindowPrefixCheckpointBytes(model);
  ASSERT_GT(bytes, 0u);
  for (const size_t count : {1u, 2u, 3u}) {
    SCOPED_TRACE(count);
    batching.max_snapshots = count;
    batching.snapshot_cache.vram_bytes = 3 * bytes + bytes / 2;
    auto cache = CacheManager::Create(model, 1);
    EXPECT_EQ(cache->DraftCheckpointVramBytes(), std::min(count, size_t{2}) * bytes);
    cache.reset();
    batching.snapshot_cache.vram_bytes = bytes + bytes / 2;
    cache = CacheManager::Create(model, 1);
    EXPECT_EQ(cache->DraftCheckpointVramBytes(), bytes);
  }
}

struct ScopedAllocatorHooks {
  struct Record {
    std::vector<std::pair<void*, size_t>> reserve_calls;
    std::vector<std::pair<void*, size_t>> alloc_calls;
    std::vector<void*> free_calls;
    size_t fail_reserve_at_call = 0;
  };

  explicit ScopedAllocatorHooks(Ort::Allocator& target)
      : allocator(target),
        original_alloc(allocator.Alloc),
        original_free(allocator.Free),
        original_reserve(allocator.Reserve) {
    active = this;
    allocator.Alloc = &ScopedAllocatorHooks::HookAlloc;
    allocator.Free = &ScopedAllocatorHooks::HookFree;
    allocator.Reserve = &ScopedAllocatorHooks::HookReserve;
  }

  ScopedAllocatorHooks(const ScopedAllocatorHooks&) = delete;
  ScopedAllocatorHooks& operator=(const ScopedAllocatorHooks&) = delete;

  ~ScopedAllocatorHooks() {
    allocator.Alloc = original_alloc;
    allocator.Free = original_free;
    allocator.Reserve = original_reserve;
    active = nullptr;
  }

  static void* ORT_API_CALL HookAlloc(OrtAllocator* alloc, size_t size) {
    void* ptr = active->original_alloc(alloc, size);
    active->record.alloc_calls.emplace_back(ptr, size);
    return ptr;
  }

  static void* ORT_API_CALL HookReserve(OrtAllocator* alloc, size_t size) {
    const size_t call_index = active->record.reserve_calls.size() + 1;
    if (active->record.fail_reserve_at_call != 0 &&
        call_index >= active->record.fail_reserve_at_call) {
      active->record.reserve_calls.emplace_back(nullptr, size);
      return nullptr;
    }
    void* ptr = active->original_reserve
                    ? active->original_reserve(alloc, size)
                    : active->original_alloc(alloc, size);
    active->record.reserve_calls.emplace_back(ptr, size);
    return ptr;
  }

  static void ORT_API_CALL HookFree(OrtAllocator* alloc, void* ptr) {
    if (ptr != nullptr) {
      active->record.free_calls.push_back(ptr);
    }
    active->original_free(alloc, ptr);
  }

  OrtAllocator& allocator;
  decltype(OrtAllocator::Alloc) original_alloc;
  decltype(OrtAllocator::Free) original_free;
  decltype(OrtAllocator::Reserve) original_reserve;
  Record record;
  static inline thread_local ScopedAllocatorHooks* active = nullptr;
};

TEST(PagedKeyValueCacheAllocationTest, UnbudgetedCacheReservesStaticKeyValueSlabsAndFreesOnDestruction) {
  auto model = LoadSyntheticPagedModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.device_memory_budget_bytes.reset();
  batching.block_size = 4;
  batching.num_blocks = 5;

  const size_t total_kv_bytes = *batching.num_blocks * PagedKeyValueCacheBytesPerBlock(model);
  ASSERT_GT(total_kv_bytes, 0u);
  ASSERT_EQ(total_kv_bytes % 4, 0u);
  const size_t expected_slab_bytes = total_kv_bytes / 4;

  ScopedAllocatorHooks hooks(model->p_device_kvcache_->GetAllocator());
  auto cache = MakePagedCache(model);

  EXPECT_TRUE(hooks.record.alloc_calls.empty());
  ASSERT_EQ(hooks.record.reserve_calls.size(), 4u);
  std::vector<void*> reserved_ptrs;
  for (const auto& [ptr, bytes] : hooks.record.reserve_calls) {
    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(bytes, expected_slab_bytes);
    reserved_ptrs.push_back(ptr);
  }

  const auto layers = cache->Cache();
  ASSERT_EQ(layers.size(), 2u);
  EXPECT_EQ(layers[0].first->GetTensorRawData(), hooks.record.reserve_calls[0].first);
  EXPECT_EQ(layers[0].second->GetTensorRawData(), hooks.record.reserve_calls[1].first);
  EXPECT_EQ(layers[1].first->GetTensorRawData(), hooks.record.reserve_calls[2].first);
  EXPECT_EQ(layers[1].second->GetTensorRawData(), hooks.record.reserve_calls[3].first);
  EXPECT_TRUE(hooks.record.free_calls.empty());

  cache.reset();
  ASSERT_EQ(hooks.record.free_calls.size(), 4u);
  auto freed_ptrs = hooks.record.free_calls;
  std::sort(reserved_ptrs.begin(), reserved_ptrs.end());
  std::sort(freed_ptrs.begin(), freed_ptrs.end());
  EXPECT_EQ(freed_ptrs, reserved_ptrs);
}

TEST(PagedKeyValueCacheAllocationTest, UnbudgetedCacheFallsBackToAllocWhenReserveIsNull) {
  auto model = LoadSyntheticPagedModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.device_memory_budget_bytes.reset();
  batching.block_size = 4;
  batching.num_blocks = 5;

  const size_t total_kv_bytes = *batching.num_blocks * PagedKeyValueCacheBytesPerBlock(model);
  ASSERT_GT(total_kv_bytes, 0u);
  const size_t expected_slab_bytes = total_kv_bytes / 4;

  ScopedAllocatorHooks hooks(model->p_device_kvcache_->GetAllocator());
  hooks.allocator.Reserve = nullptr;
  auto cache = MakePagedCache(model);

  EXPECT_TRUE(hooks.record.reserve_calls.empty());
  ASSERT_EQ(hooks.record.alloc_calls.size(), 4u);
  std::vector<void*> allocated_ptrs;
  for (const auto& [ptr, bytes] : hooks.record.alloc_calls) {
    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(bytes, expected_slab_bytes);
    allocated_ptrs.push_back(ptr);
  }

  const auto layers = cache->Cache();
  ASSERT_EQ(layers.size(), 2u);
  EXPECT_EQ(layers[0].first->GetTensorRawData(), hooks.record.alloc_calls[0].first);
  EXPECT_EQ(layers[0].second->GetTensorRawData(), hooks.record.alloc_calls[1].first);
  EXPECT_EQ(layers[1].first->GetTensorRawData(), hooks.record.alloc_calls[2].first);
  EXPECT_EQ(layers[1].second->GetTensorRawData(), hooks.record.alloc_calls[3].first);
  EXPECT_TRUE(hooks.record.free_calls.empty());

  cache.reset();
  ASSERT_EQ(hooks.record.free_calls.size(), 4u);
  auto freed_ptrs = hooks.record.free_calls;
  std::sort(allocated_ptrs.begin(), allocated_ptrs.end());
  std::sort(freed_ptrs.begin(), freed_ptrs.end());
  EXPECT_EQ(freed_ptrs, allocated_ptrs);
}

TEST(PagedKeyValueCacheAllocationTest, BudgetedCacheRequiresAllocatorReserveSupport) {
  auto model = LoadSyntheticPagedModel();
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 5;
  batching.device_memory_budget_bytes = 64 * 1024 * 1024;

  ScopedAllocatorHooks hooks(model->p_device_kvcache_->GetAllocator());
  hooks.allocator.Reserve = nullptr;
  EXPECT_THROW(
      {
        try {
          auto cache = MakePagedCache(model);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string{error.what()}.find(
                        "device_memory_budget_bytes requires allocator Reserve support."),
                    std::string::npos)
              << error.what();
          throw;
        }
      },
      std::runtime_error);
  EXPECT_TRUE(hooks.record.reserve_calls.empty());
  EXPECT_TRUE(hooks.record.alloc_calls.empty());
}

TEST(PagedKeyValueCacheAllocationTest, ThrowsBadAllocAndReleasesPriorSlabsWhenReserveReturnsNull) {
  for (const size_t fail_call : {size_t{1}, size_t{3}}) {
    SCOPED_TRACE(fail_call);
    auto model = LoadSyntheticPagedModel();
    auto& batching = *model->config_->engine.dynamic_batching;
    batching.device_memory_budget_bytes.reset();
    batching.block_size = 4;
    batching.num_blocks = 5;

    ScopedAllocatorHooks hooks(model->p_device_kvcache_->GetAllocator());
    hooks.record.fail_reserve_at_call = fail_call;
    EXPECT_THROW(MakePagedCache(model), std::bad_alloc);
    EXPECT_TRUE(hooks.record.alloc_calls.empty());
    ASSERT_EQ(hooks.record.reserve_calls.size(), fail_call);
    EXPECT_EQ(hooks.record.reserve_calls.back().first, nullptr);
    ASSERT_EQ(hooks.record.free_calls.size(), fail_call - 1);
  }
}

TEST(PagedKeyValueCacheManifestTest, TreeCompactionUsesWindowRingBlockIdsForSlidingKvAndScales) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-scales");
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = false;
  // synthetic-paged-scales declares 128 blocks on both full and windowed scale inputs (64 two-block rings).
  batching.max_batch_size = 64;
  auto& decoder = model->config_->model.decoder;
  decoder.sliding_window.emplace();
  decoder.sliding_window->window_size = 4;
  decoder.sliding_window->layers = {4};
  decoder.inputs.block_table_windowed = decoder.inputs.block_table;
  model->config_->search.chunk_size = 4;

  auto assign_target = MakeDoublesEngine(model, /*capacity=*/2, EosToken(*model)).engine;
  auto cache = MakePagedCache(model);

  // Commit 8 prompt tokens across two 4-token blocks so past_slots = 8 wraps the 2-block
  // sliding-window ring (column 2 -> ring column 0, while full-attention column 2 -> block 2).
  auto request = CreateRequestWithPrompt(
      assign_target, std::array<int32_t, 8>{2, 3, 4, 5, 6, 7, 8, 9});
  cache->Add(request);
  cache->AppendTokens(request);

  const void* req_id = request.get();
  std::array<PagedCacheReservationRequest, 1> reqs{
      PagedCacheReservationRequest{req_id, /*target_slots=*/11, /*newly_admitted=*/false, /*whole_sequence_slots=*/11}};
  auto reservation = cache->Reserve(reqs);
  const size_t cols = reservation.RequiredBlockTableColumns();
  ASSERT_EQ(cols, 3u);

  std::vector<int32_t> full_blocks(cols, -1);
  std::vector<int32_t> win_blocks(cols, -1);
  reservation.FillBlockTable(std::span<const void* const>{&req_id, 1}, cols, full_blocks);
  reservation.FillWindowBlockTable(std::span<const void* const>{&req_id, 1}, cols, win_blocks);
  ASSERT_NE(full_blocks[2], win_blocks[2]);

  std::vector<TableRowCompactionDesc> descs;
  const std::array<int32_t, 2> accepted_nodes{0, 2};
  cache->AppendTreeCompactionDescs(req_id, /*past_slots=*/8, accepted_nodes, reservation, descs);

  // 2 layers * (K + V) + 2 layers * (K_scale + V_scale) = 8 descriptors:
  //   [0, 1] = layer 1 full K/V, [2, 3] = layer 4 window K/V,
  //   [4, 5] = layer 1 full K/V scales, [6, 7] = layer 4 window K/V scales.
  ASSERT_EQ(descs.size(), 8u);
  const uint32_t expected_full_dst = static_cast<uint32_t>(full_blocks[2] * 4 + 1);
  const uint32_t expected_full_src = static_cast<uint32_t>(full_blocks[2] * 4 + 2);
  const uint32_t expected_win_dst = static_cast<uint32_t>(win_blocks[2] * 4 + 1);
  const uint32_t expected_win_src = static_cast<uint32_t>(win_blocks[2] * 4 + 2);

  for (const size_t idx : {size_t{0}, size_t{1}, size_t{4}, size_t{5}}) {
    EXPECT_EQ(descs[idx].pair_count, 1u);
    EXPECT_EQ(descs[idx].dst_rows[0], expected_full_dst) << "idx=" << idx;
    EXPECT_EQ(descs[idx].src_rows[0], expected_full_src) << "idx=" << idx;
  }
  for (const size_t idx : {size_t{2}, size_t{3}, size_t{6}, size_t{7}}) {
    EXPECT_EQ(descs[idx].pair_count, 1u);
    EXPECT_EQ(descs[idx].dst_rows[0], expected_win_dst) << "idx=" << idx;
    EXPECT_EQ(descs[idx].src_rows[0], expected_win_src) << "idx=" << idx;
  }
}

}  // namespace
}  // namespace test
}  // namespace Generators
