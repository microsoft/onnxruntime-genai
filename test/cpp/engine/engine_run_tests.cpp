// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Component-contract tests for Engine::Run. They wire an Engine with recording cache-manager
// and model-executor doubles over a tiny CPU fixture model. The doubles never run the model: the
// executor fabricates end-of-stream logits so each scheduled request's real greedy search completes
// deterministically. This lets the tests assert how Run orchestrates its collaborators -- that it
// allocates a batch before decoding it, decodes once per internal cycle, drains ready requests
// without redundant model runs, and forms a fresh batch across runs under capacity backpressure.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "scoped-environment-variable.h"
#include "engine_test_helpers.h"
#include "engine/decoders/simple_decoder.h"
#include "engine_test_doubles.h"
#include "engine/scheduled_requests.h"
#include "decoding/speculative_sampling.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/processor.h"
#include "models/preprocessing/qwen2_5_vl_image_processor.h"
#include "models/utils.h"
#include "../windowed_kv_test_graphs.h"

namespace Generators {
namespace test {

struct EngineRunTestAccess {
  static PrefixSnapshotCache* SnapshotCache(const Engine& engine) {
    return engine.snapshot_cache_.get();
  }

  static EngineHealth Health(const Engine& engine) { return engine.health_; }
  static std::pair<int64_t, int64_t> MtpShadowLengths(const Engine& engine, const Request& target) {
    const auto& shadow = engine.mtp_requests_.at(&target);
    return {shadow->CurrentSequenceLength(), shadow->ProcessedSequenceLength()};
  }
  static size_t IndexShareViewCount(const Engine& engine) {
    return engine.mtp_indexshare_buffers_.views.size();
  }
  static bool HasGenericMtpBanks(const Engine& engine) {
    return !engine.mtp_chain_state_.buffers.empty();
  }
  static Model& MtpModel(Engine& engine) { return *engine.mtp_model_; }
  static State& DecoderState(ScheduledRequests& scheduled_requests) {
    return *scheduled_requests.decoder_state_;
  }

  static void PublishDraftResults(
      Engine& engine, std::span<Request* const> requests,
      const std::vector<std::vector<TargetTokenSelection>>& distributions) {
    engine.dflash2_feeds_.clear();
    engine.dflash2_drafts_.assign(requests.size(), {});
    engine.dflash2_draft_distributions_ = distributions;
    engine.dflash2_draft_widths_.assign(requests.size(), 1);
    for (Request* request : requests)
      engine.dflash2_feeds_.push_back({.request = request});
    engine.PublishDflash2DraftResults();
  }

  static void PublishLattice(Engine& engine, Request& request, Dflash2Lattice lattice,
                             size_t width) {
    engine.dflash2_feeds_.assign(1, {.request = &request});
    engine.dflash2_drafts_.assign(1, {});
    engine.dflash2_draft_distributions_.assign(1, {});
    engine.dflash2_lattices_.assign(1, std::move(lattice));
    engine.dflash2_draft_widths_.assign(1, width);
    engine.PublishDflash2DraftResults();
  }

  static std::vector<int32_t> StagedDrafts(const Request& request) {
    return request.draft_tokens_;
  }

  static size_t DraftDistributionCount(const Request& request) {
    return request.draft_token_distributions_.size();
  }

  static int32_t DraftToken(const Request& request) {
    return request.draft_tokens_.front();
  }

  static void SetCheckpointFeeds(
      Engine& engine, std::span<const std::shared_ptr<const Dflash2PrefixCheckpoint>> checkpoints) {
    engine.dflash2_feeds_.clear();
    for (const auto& checkpoint : checkpoints) {
      engine.dflash2_feeds_.push_back({.prefix_checkpoint = checkpoint, .first_position = 8});
    }
  }

  static void ReleaseConsumedCheckpoints(Engine& engine) {
    engine.ReleaseConsumedDflash2Checkpoints();
  }

  static bool HasCheckpointLease(const Engine& engine, size_t index) {
    return engine.dflash2_feeds_.at(index).prefix_checkpoint != nullptr;
  }

  static size_t FeedFirstPosition(const Engine& engine, size_t index) {
    return engine.dflash2_feeds_.at(index).first_position;
  }
};

namespace {

class ScopedFailingCheckpointDevice final : public DeviceInterface {
 public:
  explicit ScopedFailingCheckpointDevice(Model& model)
      : model_{model}, inner_{*model.p_device_kvcache_} {
    model_.p_device_kvcache_ = this;
  }
  ScopedFailingCheckpointDevice(const ScopedFailingCheckpointDevice&) = delete;
  ScopedFailingCheckpointDevice& operator=(const ScopedFailingCheckpointDevice&) = delete;
  ~ScopedFailingCheckpointDevice() { model_.p_device_kvcache_ = &inner_; }

  void FailNextWrapWhen(std::function<bool()> predicate) {
    failure_predicate_ = std::move(predicate);
  }
  size_t FailureCount() const { return failure_count_; }
  void FailAfterNextFirstCompaction() { fail_after_compaction_ = true; }
  bool CompactedBeforeFailure() const { return compacted_before_failure_; }

  DeviceType GetType() const override { return inner_.GetType(); }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    inner_.InitOrt(api, allocator);
  }
  Ort::Allocator& GetAllocator() override { return inner_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return inner_.GetMemoryInfo();
  }
  std::string GetExecutionProviderName() const override {
    return inner_.GetExecutionProviderName();
  }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return inner_.AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    if (failure_predicate_ && failure_predicate_()) {
      failure_predicate_ = {};
      ++failure_count_;
      throw std::bad_alloc{};
    }
    return inner_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return inner_.CreateGreedy(params);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return inner_.CreateBeam(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return inner_.CreateKeyValueCache(state);
  }
  void Synchronize() override { inner_.Synchronize(); }
  void ReplayStateUpdates(const StateUpdateReplayDesc* descs, size_t count) override {
    inner_.ReplayStateUpdates(descs, count);
  }
  void CompactTableRows(const TableRowCompactionDesc* descs, size_t count) override {
    if (count != 0 && fail_after_compaction_) {
      fail_after_compaction_ = false;
      auto first = descs[0];
      first.pair_count = 1;
      inner_.CompactTableRows(&first, 1);
      compacted_before_failure_ = true;
      throw std::runtime_error("Injected failure after the first KV row was compacted.");
    }
    inner_.CompactTableRows(descs, count);
  }
  bool SupportsOffsetTensorViews() const override {
    return inner_.SupportsOffsetTensorViews();
  }
  bool SupportsTransactionalFixedState() const override {
    return inner_.SupportsTransactionalFixedState();
  }
  bool SupportsCompactStateReplay() const override {
    return inner_.SupportsCompactStateReplay();
  }

 private:
  Model& model_;
  DeviceInterface& inner_;
  std::function<bool()> failure_predicate_;
  size_t failure_count_{};
  bool fail_after_compaction_{};
  bool compacted_before_failure_{};
};

class NativeTensorReference {
 public:
  static NativeTensorReference Calibration(const std::filesystem::path& path, bool compare) {
    auto calibration_path = path;
    calibration_path += ".calibration";
    return NativeTensorReference{calibration_path, compare};
  }

  NativeTensorReference(const std::filesystem::path& path, bool compare)
      : compare_{compare} {
    if (compare) {
      input_.open(path, std::ios::binary);
      if (!input_) throw std::runtime_error("Cannot open native tensor reference.");
    } else {
      output_.open(path, std::ios::binary | std::ios::trunc);
      if (!output_) throw std::runtime_error("Cannot create native tensor reference.");
    }
  }

  void Record(std::string_view name, std::span<const uint8_t> bytes) {
    const std::string header = std::string{name} + " " + std::to_string(bytes.size()) + "\n";
    if (total_bytes_ + header.size() + bytes.size() > 100ull * 1024 * 1024 * 1024)
      throw std::runtime_error("Native tensor reference exceeds 100 GiB limit.");
    if (compare_) {
      std::string expected_header;
      std::getline(input_, expected_header);
      if (expected_header + "\n" != header)
        throw std::runtime_error("Native reference record mismatch: " + std::string{name});
      std::vector<uint8_t> expected(std::min<size_t>(bytes.size(), 1024 * 1024));
      for (size_t offset = 0; offset < bytes.size(); offset += expected.size()) {
        const size_t count = std::min(expected.size(), bytes.size() - offset);
        input_.read(reinterpret_cast<char*>(expected.data()), count);
        if (static_cast<size_t>(input_.gcount()) != count)
          throw std::runtime_error("Truncated native reference: " + std::string{name});
        const auto difference = std::mismatch(expected.begin(), expected.begin() + count,
                                              bytes.begin() + offset);
        if (difference.first != expected.begin() + count)
          throw std::runtime_error("Native tensor mismatch: " + std::string{name} +
                                   " byte " + std::to_string(offset + difference.first - expected.begin()));
      }
    } else {
      output_.write(header.data(), header.size());
      output_.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
      if (!output_) throw std::runtime_error("Native tensor reference write failed.");
    }
    total_bytes_ += header.size() + bytes.size();
    ++records_;
  }

  void Tensor(const Model& model, std::string name, OrtValue& value,
              size_t offset = 0, std::optional<size_t> count = std::nullopt) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    const size_t size = Ort::SizeOf(info->GetElementType()) * info->GetElementCount();
    const size_t length = count.value_or(size);
    if (offset > size || length > size - offset)
      throw std::runtime_error("Native capture tensor range exceeds storage.");
    name += " type=" + std::to_string(info->GetElementType()) + " shape=";
    for (const int64_t dimension : info->GetShape()) name += std::to_string(dimension) + ",";
    auto bytes = std::span<uint8_t>{value.GetTensorMutableData<uint8_t>() + offset, length};
    if (value.GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_GPU) {
      auto device_bytes = model.p_device_->WrapMemory<uint8_t>(bytes);
      Record(name, device_bytes.CopyDeviceToCpu());
    } else {
      Record(name, bytes);
    }
  }

  void Finish() {
    if (compare_ && input_.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("Native reference contains unmatched trailing records.");
    output_.flush();
    std::cout << "NATIVE_REFERENCE records=" << records_ << " bytes=" << total_bytes_ << '\n';
  }

 private:
  bool compare_{};
  std::ifstream input_;
  std::ofstream output_;
  uint64_t total_bytes_{};
  size_t records_{};
};

class NativeCaptureExecutor : public ModelExecutor {
 public:
  NativeCaptureExecutor(std::shared_ptr<Model> model,
                        std::shared_ptr<CacheManager> cache,
                        std::unique_ptr<ModelExecutor> executor,
                        NativeTensorReference& reference, std::string role)
      : model_{std::move(model)}, cache_{std::move(cache)}, executor_{std::move(executor)}, reference_{reference}, role_{std::move(role)} {}

  bool SupportsDraftVerification() const override {
    return executor_->SupportsDraftVerification();
  }
  bool SupportsDraftTreeVerification() const override {
    return executor_->SupportsDraftTreeVerification();
  }

  void Decode(ScheduledRequests& requests, ExecutionContext& context) override {
    const std::string prefix = role_ + "/" + std::to_string(step_++);
    for (const auto& binding : context.fixed_state_bindings)
      reference_.Tensor(*model_, prefix + "/committed/" + binding.input_name, *binding.input);
    const auto snapshot = cache_->Snapshot();
    State* cache_state = cache_->Cache();
    if (cache_state && !snapshot.requests.empty()) {
      if (requests.size() != 1 || snapshot.requests.size() != 1 ||
          !snapshot.window_blocks.requests.empty())
        throw std::runtime_error("Native capture requires one non-windowed request.");
      const auto& committed = snapshot.requests.front();
      for (size_t index = 0; index < cache_state->inputs_.size(); ++index) {
        OrtValue* value = cache_state->inputs_[index];
        const auto info = value->GetTensorTypeAndShapeInfo();
        const auto shape = info->GetShape();
        if (shape.size() != 4) continue;
        if (static_cast<size_t>(shape[1]) != snapshot.block_size)
          throw std::runtime_error("Native capture encountered unexpected KV layout.");
        const size_t slot_bytes = shape[2] * shape[3] * Ort::SizeOf(info->GetElementType());
        size_t remaining = committed.used_slots;
        for (size_t block = 0; remaining; ++block) {
          const size_t slots = std::min(remaining, snapshot.block_size);
          reference_.Tensor(*model_, prefix + "/committed/" + cache_state->input_names_[index] + "/logical-block-" + std::to_string(block),
                            *value, committed.block_ids.at(block) * snapshot.block_size * slot_bytes,
                            slots * slot_bytes);
          remaining -= slots;
        }
      }
    }
    executor_->Decode(requests, context);
    State& state = EngineRunTestAccess::DecoderState(requests);
    bool found_logits = false;
    for (size_t index = 0; index < state.outputs_.size(); ++index) {
      if (std::string_view{state.output_names_[index]} == model_->config_->model.decoder.outputs.logits) {
        reference_.Tensor(*model_, prefix + "/logits", *state.outputs_[index]);
        found_logits = true;
      }
    }
    if (!found_logits) throw std::runtime_error("Native capture could not find raw decoder logits.");
  }

 private:
  std::shared_ptr<Model> model_;
  std::shared_ptr<CacheManager> cache_;
  std::unique_ptr<ModelExecutor> executor_;
  NativeTensorReference& reference_;
  std::string role_;
  size_t step_{};
};

class PackedStepCaptureExecutor : public ModelExecutor {
 public:
  PackedStepCaptureExecutor(std::shared_ptr<Model> model,
                            std::unique_ptr<ModelExecutor> executor,
                            NativeTensorReference& reference, int32_t teacher_token)
      : model_{std::move(model)}, executor_{std::move(executor)}, reference_{reference}, teacher_token_{teacher_token} {}

  void Decode(ScheduledRequests& requests, ExecutionContext& context) override {
    if (requests.size() != 1)
      throw std::runtime_error("Packed calibration capture requires one request.");
    model_->p_device_->Synchronize();
    const std::string prefix = "step/" + std::to_string(step_++);
    std::vector<std::string_view> state_names;
    for (const auto& binding : context.fixed_state_bindings) {
      state_names.push_back(binding.input_name);
      reference_.Tensor(*model_, prefix + "/pre/" + binding.input_name, *binding.input);
    }
    executor_->Decode(requests, context);
    model_->p_device_->Synchronize();
    State& state = EngineRunTestAccess::DecoderState(requests);
    std::string layout;
    for (size_t index = 0; index < state.inputs_.size(); ++index) {
      const auto name = std::string_view{state.input_names_[index]};
      if (std::find(state_names.begin(), state_names.end(), name) == state_names.end())
        reference_.Tensor(*model_, prefix + "/feed/" + std::string{name}, *state.inputs_[index]);
      layout += std::string{name} + " device=" +
                std::to_string(state.inputs_[index]->GetTensorMemoryInfo().GetDeviceType()) + "\n";
    }
    OrtValue* logits = nullptr;
    for (size_t index = 0; index < state.outputs_.size(); ++index) {
      const auto name = std::string_view{state.output_names_[index]};
      reference_.Tensor(*model_, prefix + "/post/" + std::string{name}, *state.outputs_[index]);
      for (size_t input = 0; input < state.inputs_.size(); ++input)
        if (state.outputs_[index]->GetTensorMutableData<uint8_t>() ==
            state.inputs_[input]->GetTensorMutableData<uint8_t>())
          layout += std::string{name} + " aliases=" + state.input_names_[input] + "\n";
      if (name == model_->config_->model.decoder.outputs.logits)
        logits = state.outputs_[index];
    }
    reference_.Record(prefix + "/layout",
                      {reinterpret_cast<const uint8_t*>(layout.data()), layout.size()});
    if (!logits || logits->GetTensorTypeAndShapeInfo()->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("Teacher-forced capture requires FLOAT logits.");
    if (requests[0]->IsChunkComplete()) {
      const auto info = logits->GetTensorTypeAndShapeInfo();
      const size_t vocabulary = static_cast<size_t>(info->GetShape().back());
      if (teacher_token_ < 0 || static_cast<size_t>(teacher_token_) >= vocabulary)
        throw std::runtime_error("Teacher token is outside the vocabulary.");
      auto forced = model_->p_device_->WrapMemory<float>(
          {logits->GetTensorMutableData<float>(), info->GetElementCount()});
      auto cpu = forced.CpuSpan();
      std::fill(cpu.begin(), cpu.end(), 0.0f);
      for (size_t row = 0; row < cpu.size() / vocabulary; ++row)
        cpu[row * vocabulary + teacher_token_] = 1.0f;
      forced.CopyCpuToDevice();
      model_->p_device_->Synchronize();
    }
  }

 private:
  std::shared_ptr<Model> model_;
  std::unique_ptr<ModelExecutor> executor_;
  NativeTensorReference& reference_;
  int32_t teacher_token_;
  size_t step_{};
};

TEST(EngineNativeCaptureTest, PackedImageContinuationCalibrationTrace) {
  const char* model_path = std::getenv("GENAI_NATIVE_CAPTURE_MODEL");
  const char* reference_path = std::getenv("GENAI_NATIVE_CAPTURE_REFERENCE");
  const char* image_path = std::getenv("GENAI_NATIVE_CAPTURE_IMAGE");
  if (!model_path || !*model_path || !reference_path || !*reference_path || !image_path || !*image_path)
    GTEST_SKIP() << "Set native capture model, reference and image paths for real calibration validation.";
  auto config = CreateConfig(GetOrtEnv(), model_path);
  const char* overlay = std::getenv("GENAI_NATIVE_CAPTURE_CONFIG_OVERLAY");
  if (overlay && *overlay)
    OverlayConfig(*config, overlay);
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  Tokenizer tokenizer{*model->config_};
  const auto teacher = tokenizer.Encode("x");
  ASSERT_EQ(teacher.size(), 1u);
  ASSERT_EQ(std::find(model->config_->model.eos_token_id.begin(),
                      model->config_->model.eos_token_id.end(), teacher[0]),
            model->config_->model.eos_token_id.end());
  const char* compare = std::getenv("GENAI_NATIVE_CAPTURE_COMPARE");
  auto reference = NativeTensorReference::Calibration(reference_path, compare && std::string_view{compare} == "1");
  auto dependencies = Engine::CreateDependencies(model);
  ASSERT_FALSE(dependencies.mtp_model_executor);
  dependencies.model_executor = std::make_unique<PackedStepCaptureExecutor>(
      model, std::move(dependencies.model_executor), reference, teacher[0]);
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  auto request = CreateEngineRequest(engine, 512);
  const std::array<const char*, 1> paths{image_path};
  auto images = LoadImages(paths);
  std::string prompt;
  while (tokenizer.Encode(prompt.c_str()).size() < 250)
    prompt += "x ";
  prompt += "<|vision_start|><|image_pad|><|vision_end|>\nDescribe the image.";
  const std::array<std::string, 3> prompts{prompt, "\nExplain the code.", "\nCheck this image: <|vision_start|><|image_pad|><|vision_end|>"};
  for (size_t turn = 0; turn < prompts.size(); ++turn) {
    TurnOptions options;
    options.do_sample = false;
    options.max_generated_tokens = 3;
    const auto turn_id = request->BeginTurn(prompts[turn], options, turn == 1 ? nullptr : images.get());
    ASSERT_EQ(turn_id, turn + 1);
    size_t tokens = 0;
    bool finished = false;
    size_t runs = 0;
    while (engine->HasPendingRequests()) {
      ASSERT_LT(runs++, 2048u);
      const auto event = RunOne(*engine);
      ASSERT_FALSE(event.flags & EngineEventFlagFailed);
      if (event.flags & EngineEventFlagToken) {
        EXPECT_EQ(event.token, teacher[0]);
        ++tokens;
      }
      if (event.flags & EngineEventFlagTurnFinished)
        finished = true;
    }
    ASSERT_TRUE(finished);
    EXPECT_EQ(tokens, 3u);
  }
  EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 0u);
  engine->CloseRequest(request);
  reference.Finish();
}

TEST(EngineNativeCaptureTest, Bf16PixelsUseSourceNearestEvenRounding) {
  const char* model_path = std::getenv("GENAI_NATIVE_CAPTURE_MODEL");
  const char* image_path = std::getenv("GENAI_NATIVE_CAPTURE_IMAGE");
  if (!model_path || !*model_path || !image_path || !*image_path)
    GTEST_SKIP() << "Set native capture model and image paths for actual pixel conversion validation.";
  auto config = CreateConfig(GetOrtEnv(), model_path);
  const char* overlay = std::getenv("GENAI_NATIVE_CAPTURE_CONFIG_OVERLAY");
  if (overlay && *overlay)
    OverlayConfig(*config, overlay);
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(
      CreateModel(GetOrtEnv(), std::move(config)));
  ASSERT_TRUE(model);
  ASSERT_TRUE(model->vision_);
  LingImageProcessor float_processor{*model->config_, model->session_info_};
  LingImageProcessor bf16_processor{*model->config_, model->vision_->session_info};
  const std::array<const char*, 1> paths{image_path};
  auto images = LoadImages(paths);
  const Tokenizer tokenizer{*model->config_};
  const std::string prompt = "<|vision_start|><|image_pad|><|vision_end|>";
  const Payload payload{prompt, {}, images.get(), nullptr};
  const auto floating = float_processor.Process(tokenizer, payload);
  const auto bf16 = bf16_processor.Process(tokenizer, payload);
  const auto& input = *floating->at(std::string{Config::Defaults::PixelValuesName});
  const auto& actual = *bf16->at(std::string{Config::Defaults::PixelValuesName});
  ASSERT_EQ(input.GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(actual.GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  ASSERT_EQ(input.GetShape(), actual.GetShape());
  const auto count = input.GetElementCount();
  const auto* source = input.GetData<float>();
  const auto* converted = actual.GetData<uint16_t>();
  size_t mismatches = 0;
  for (size_t index = 0; index < count; ++index) {
    const float value = source[index];
    ASSERT_TRUE(std::isfinite(value));
    const uint16_t truncated = Float32ToBFloat16(value);
    const uint16_t adjacent = static_cast<uint16_t>(truncated + 1u);
    const float truncated_distance = std::abs(value - BFloat16ToFloat32(truncated));
    const float adjacent_distance = std::abs(value - BFloat16ToFloat32(adjacent));
    const uint16_t expected = truncated_distance < adjacent_distance || (truncated_distance == adjacent_distance && (truncated & 1u) == 0) ? truncated : adjacent;
    if (converted[index] != expected)
      ++mismatches;
  }
  EXPECT_EQ(mismatches, 0u);
}

TEST(EngineNativeCaptureTest, StreamedBytesDetectMismatch) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("genai-native-reference-" + std::to_string(std::random_device{}()) + ".bin");
  const std::array<uint8_t, 3> original{1, 2, 3};
  {
    NativeTensorReference reference{path, false};
    reference.Record("tensor", original);
    reference.Finish();
  }
  {
    NativeTensorReference reference{path, true};
    EXPECT_NO_THROW(reference.Record("tensor", original));
    EXPECT_NO_THROW(reference.Finish());
  }
  {
    NativeTensorReference reference{path, true};
    const std::array<uint8_t, 3> changed{1, 4, 3};
    EXPECT_THROW(reference.Record("tensor", changed), std::runtime_error);
  }
  std::filesystem::remove(path);
}

TEST(EngineNativeCaptureTest, CalibrationReferencePreservesLifecycleAndComparison) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("genai-native-reference-" + std::to_string(std::random_device{}()) + ".bin");
  auto calibration_path = path;
  calibration_path += ".calibration";
  const std::array<uint8_t, 3> lifecycle{1, 2, 3};
  const std::array<uint8_t, 3> calibration{4, 5, 6};
  {
    NativeTensorReference reference{path, false};
    reference.Record("tensor", lifecycle);
    reference.Finish();
  }
  EXPECT_THROW(NativeTensorReference::Calibration(path, true), std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(calibration_path));
  {
    auto reference = NativeTensorReference::Calibration(path, false);
    reference.Record("tensor", calibration);
    reference.Finish();
  }
  {
    NativeTensorReference reference{path, true};
    EXPECT_NO_THROW(reference.Record("tensor", lifecycle));
    EXPECT_NO_THROW(reference.Finish());
  }
  {
    auto reference = NativeTensorReference::Calibration(path, true);
    EXPECT_NO_THROW(reference.Record("tensor", calibration));
    EXPECT_NO_THROW(reference.Finish());
  }
  {
    auto reference = NativeTensorReference::Calibration(path, true);
    EXPECT_THROW(reference.Record("tensor", lifecycle), std::runtime_error);
  }
  std::filesystem::remove(path);
  std::filesystem::remove(calibration_path);
}

size_t NativeCaptureCount(const char* value, size_t fallback) {
  if (!value || !*value) return fallback;
  const std::string_view text{value};
  size_t count{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), count);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || count == 0 || count > 262144)
    throw std::runtime_error("Native capture count must be an integer between 1 and 262144.");
  return count;
}

TEST(EngineNativeCaptureTest, CaptureCountsRejectInvalidValues) {
  EXPECT_EQ(NativeCaptureCount(nullptr, 512), 512u);
  EXPECT_EQ(NativeCaptureCount("", 512), 512u);
  EXPECT_EQ(NativeCaptureCount("2048", 512), 2048u);
  EXPECT_EQ(NativeCaptureCount("262144", 512), 262144u);
  for (const char* value : {"0", "-1", " 512", "512x", "262145", "18446744073709551616"})
    EXPECT_THROW(NativeCaptureCount(value, 512), std::runtime_error);
}

TEST(EngineNativeCaptureTest, RealModelLifecycleLogitsAndCommittedState) {
  const char* model_path = std::getenv("GENAI_NATIVE_CAPTURE_MODEL");
  const char* reference_path = std::getenv("GENAI_NATIVE_CAPTURE_REFERENCE");
  if (!model_path || !*model_path || !reference_path || !*reference_path)
    GTEST_SKIP() << "Set GENAI_NATIVE_CAPTURE_MODEL and GENAI_NATIVE_CAPTURE_REFERENCE for actual-model validation.";
  const size_t prompt_tokens = NativeCaptureCount(std::getenv("GENAI_NATIVE_CAPTURE_PROMPT_TOKENS"), 512);
  const size_t session_tokens = NativeCaptureCount(std::getenv("GENAI_NATIVE_CAPTURE_SESSION_TOKENS"), 4096);
  ASSERT_LE(prompt_tokens + 512, session_tokens);
  std::cout << "NATIVE_BOUNDS prompt=" << prompt_tokens << " session=" << session_tokens << " width=3\n";
  const char* compare = std::getenv("GENAI_NATIVE_CAPTURE_COMPARE");
  NativeTensorReference reference{reference_path, compare && std::string_view{compare} == "1"};
  auto config = CreateConfig(GetOrtEnv(), model_path);
  const char* overlay = std::getenv("GENAI_NATIVE_CAPTURE_CONFIG_OVERLAY");
  if (overlay && *overlay) {
    OverlayConfig(*config, overlay);
    std::cout << "NATIVE_CONFIG_OVERLAY " << overlay << '\n';
  }
  config->speculative.max_draft_tokens = 3;
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto dependencies = Engine::CreateDependencies(model);
  dependencies.model_executor = std::make_unique<NativeCaptureExecutor>(
      model, dependencies.cache_manager, std::move(dependencies.model_executor), reference, "target");
  if (dependencies.mtp_model_executor)
    dependencies.mtp_model_executor = std::make_unique<NativeCaptureExecutor>(
        dependencies.mtp_model, dependencies.mtp_cache_manager,
        std::move(dependencies.mtp_model_executor), reference, "mtp");
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  auto request = CreateEngineRequest(engine, session_tokens);
  Tokenizer tokenizer{*model->config_};
  std::string text;
  for (size_t repeat = 0; repeat < prompt_tokens; ++repeat)
    text += "Write a Python function that merges sorted integer lists without modifying either input. ";
  auto prompt = tokenizer.Encode(text.c_str());
  ASSERT_GE(prompt.size(), prompt_tokens);
  prompt.resize(prompt_tokens);
  const auto continuation = tokenizer.Encode("\nContinue with an explanation of time complexity.");
  auto turn = [&](std::string label, std::span<const int32_t> tokens, size_t limit, bool cancel = false) {
    TurnOptions options;
    options.do_sample = false;
    options.max_generated_tokens = limit;
    const uint64_t turn_id = request->BeginTurn(tokens, options);
    size_t emitted = 0;
    bool cancelled = false;
    bool finished = false;
    while (engine->HasPendingRequests()) {
      const auto event = RunOne(*engine);
      if (event.flags & EngineEventFlagFailed) throw std::runtime_error("Native capture request failed.");
      const std::array<uint64_t, 5> values{event.turn_id, event.flags,
                                           static_cast<uint64_t>(static_cast<uint32_t>(event.token)),
                                           static_cast<uint64_t>(event.finish_reason),
                                           static_cast<uint64_t>(request->ProcessedSequenceLength())};
      reference.Record(label + "/event",
                       std::span<const uint8_t>{reinterpret_cast<const uint8_t*>(values.data()), sizeof(values)});
      if (event.flags & EngineEventFlagToken) ++emitted;
      if (event.flags & EngineEventFlagTurnFinished) finished = true;
      if (cancel && !cancelled && emitted >= 6) {
        if (!engine->CancelRequest(request, turn_id)) throw std::runtime_error("Native capture cancellation failed.");
        cancelled = true;
      }
    }
    if (!finished || !emitted || (cancel && !cancelled))
      throw std::runtime_error("Native capture lifecycle coverage incomplete.");
    return turn_id;
  };
  turn("initial", prompt, 32);
  turn("continuation", continuation, 24);
  const auto discarded = turn("discarded", continuation, 16);
  request->RewindToStartOfTurn(discarded);
  turn("after_rewind", continuation, 24);
  turn("cancelled", continuation, 64, true);
  turn("after_cancel", continuation, 24);
  turn("final_state_probe", continuation, 1);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_GT(stats.partial_accept_rounds, 0u);
  EXPECT_GT(stats.zero_accept_rounds, 0u);
  EXPECT_GT(stats.full_accept_rounds, 0u);
  EXPECT_EQ(stats.mtp_failures, 0u);
  EXPECT_EQ(stats.standard_fallback_steps, 0u);
  std::cout << "NATIVE_ROUNDS partial=" << stats.partial_accept_rounds << " zero="
            << stats.zero_accept_rounds << " full=" << stats.full_accept_rounds << '\n';
  engine->CloseRequest(request);
  reference.Finish();
}

class TestBarrier {
 public:
  explicit TestBarrier(size_t participant_count)
      : remaining_{participant_count} {}

  void ArriveAndWait() {
    std::unique_lock lock{mutex_};
    if (--remaining_ == 0) {
      condition_.notify_all();
      return;
    }
    condition_.wait(lock, [this] { return remaining_ == 0; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  size_t remaining_;
};

struct ExternalRequestRaceProbe
    : std::enable_shared_from_this<ExternalRequestRaceProbe>,
      ExternalRefCounted<ExternalRequestRaceProbe> {
  explicit ExternalRequestRaceProbe(
      std::shared_ptr<std::atomic<bool>> destroyed)
      : destroyed_{std::move(destroyed)} {}

  ~ExternalRequestRaceProbe() {
    destroyed_->store(true, std::memory_order_release);
  }

  std::shared_ptr<std::atomic<bool>> destroyed_;
};

std::vector<int32_t> Prompt(int32_t seed) {
  const int32_t base = 2 + (seed % 8);
  return {base, base + 1, base + 2};
}

// A nearly deterministic sampled turn policy: top-k 3 at a very low temperature with a fixed seed,
// so the sampled and speculative-sampled paths take their random branches while still selecting a
// predictable token.
TurnOptions SampledTurnOptions(uint64_t seed = 1234) {
  TurnOptions options;
  options.do_sample = true;
  options.top_k = 3;
  options.temperature = 0.01f;
  options.seed = seed;
  return options;
}

TargetTokenSelection SingletonDraftDistribution(int32_t token) {
  TargetTokenSelection distribution;
  distribution.indices.push_back(token);
  distribution.probs.push_back(1.0f);
  return distribution;
}

TEST(TopKTargetSelectionTest, RenormalizesAfterTopPTruncation) {
  EffectiveTurnPolicy policy;
  policy.top_k = 3;
  policy.top_p = 0.7f;
  policy.temperature = 1.0f;
  const std::array<int32_t, 3> tokens{11, 12, 13};
  const std::array<float, 3> scores{std::log(0.5f), std::log(0.3f), std::log(0.2f)};

  const auto selection = BuildTopKTargetSelection(tokens, scores, policy);

  EXPECT_EQ(selection.indices, (std::vector<int32_t>{11, 12}));
  ASSERT_EQ(selection.probs.size(), 2u);
  EXPECT_NEAR(selection.probs[0], 0.625f, 1e-6f);
  EXPECT_NEAR(selection.probs[1], 0.375f, 1e-6f);
}

TEST(HostVerificationArgMaxTest, PreservesFirstMaximumAndScalarNanHandling) {
  const auto scalar_argmax = [](std::span<const float> values) -> int32_t {
    if (values.empty()) {
      return 0;
    }
    size_t best_index = 0;
    float best_value = values[0];
    for (size_t i = 1; i < values.size(); ++i) {
      if (best_value < values[i]) {
        best_value = values[i];
        best_index = i;
      }
    }
    return static_cast<int32_t>(best_index);
  };

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> logits(248323, -inf);
  logits[2] = nan;
  logits[15] = -0.0f;
  logits[16] = 0.0f;
  EXPECT_EQ(HostVerificationArgMax(logits), 15);
  EXPECT_EQ(HostVerificationArgMax(logits), scalar_argmax(logits));

  logits.back() = inf;
  EXPECT_EQ(HostVerificationArgMax(logits), static_cast<int32_t>(logits.size() - 1));
  EXPECT_EQ(HostVerificationArgMax(logits), scalar_argmax(logits));

  logits[248000] = inf;
  logits[248016] = std::numeric_limits<float>::signaling_NaN();
  EXPECT_EQ(HostVerificationArgMax(logits), 248000);
  EXPECT_EQ(HostVerificationArgMax(logits), scalar_argmax(logits));

  logits[0] = nan;
  EXPECT_EQ(HostVerificationArgMax(logits), 0);
  EXPECT_EQ(HostVerificationArgMax(logits), scalar_argmax(logits));

  // Exercise the scalar fallback (< 16 elements) with NaNs, signed zeros, and infinities.
  std::array<float, 6> small_logits{-inf, nan, -0.0f, 0.0f, -inf, nan};
  EXPECT_EQ(HostVerificationArgMax(small_logits), 2);
  EXPECT_EQ(HostVerificationArgMax(small_logits), scalar_argmax(small_logits));
  small_logits[4] = inf;
  EXPECT_EQ(HostVerificationArgMax(small_logits), 4);
  EXPECT_EQ(HostVerificationArgMax(small_logits), scalar_argmax(small_logits));
  small_logits[0] = nan;
  EXPECT_EQ(HostVerificationArgMax(small_logits), 0);
  EXPECT_EQ(HostVerificationArgMax(small_logits), scalar_argmax(small_logits));
}

TEST(HostVerificationArgMaxTest, MatchesScalarAcrossSizesTiesAndTailMaxima) {
  const auto scalar_argmax = [](std::span<const float> values) -> int32_t {
    if (values.empty()) {
      return 0;
    }
    size_t best_index = 0;
    float best_value = values[0];
    for (size_t i = 1; i < values.size(); ++i) {
      if (best_value < values[i]) {
        best_value = values[i];
        best_index = i;
      }
    }
    return static_cast<int32_t>(best_index);
  };

  EXPECT_EQ(HostVerificationArgMax({}), 0);

  std::mt19937 rng{42};
  std::uniform_real_distribution<float> dist{-20.0f, 20.0f};
  for (const size_t size : {1u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 257u}) {
    std::vector<float> logits(size);
    for (float& value : logits) {
      value = dist(rng);
    }
    EXPECT_EQ(HostVerificationArgMax(logits), scalar_argmax(logits)) << "size=" << size;

    // Place a tie spanning the vector/tail boundary when possible.
    logits.back() = 100.0f;
    EXPECT_EQ(HostVerificationArgMax(logits), static_cast<int32_t>(size - 1))
        << "tail max size=" << size;
    if (size > 1) {
      logits[size / 2] = 100.0f;
      EXPECT_EQ(HostVerificationArgMax(logits), static_cast<int32_t>(size / 2))
          << "first tie size=" << size;
    }
  }
}

uint64_t SeedWithFirstHostDrawBetween(float lower, float upper) {
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  for (uint32_t seed = 0; seed < 100000; ++seed) {
    std::mt19937 rng{seed};
    const float draw = uniform(rng);
    if (lower < draw && draw < upper) {
      return seed;
    }
  }
  throw std::runtime_error("Could not find a seed with the requested host RNG draw.");
}

std::vector<float> ThreeWayTargetLogits(size_t vocab_size) {
  std::vector<float> logits(vocab_size, -100.0f);
  logits[11] = std::log(0.55f);
  logits[12] = std::log(0.30f);
  logits[13] = std::log(0.15f);
  return logits;
}

std::vector<int32_t> RunSeededRatioProposal(
    const std::shared_ptr<Model>& model, uint64_t seed, bool retry_before_verify) {
  const int32_t eos = EosToken(*model);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(2);
  auto options = SampledTurnOptions(seed);
  options.temperature = 1.0f;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  if (RunOne(*engine.engine).request != request) {
    throw std::runtime_error("Sampled ratio test failed to prefill its request.");
  }

  TargetTokenSelection draft_distribution;
  draft_distribution.indices = {11, 12};
  draft_distribution.probs = {0.5f, 0.5f};
  request->SetDraftTokenDistributions(std::array{draft_distribution});
  engine.executor->SetVerifyRowTokens({11, 25});

  if (retry_before_verify) {
    engine.executor->SetNextFailure(ScriptedExecutionFailure::RetryableBeforeExecution);
    if (RunOne(*engine.engine).flags != EngineEventFlagRetryable ||
        request->PendingDraftTokenCount() != 1) {
      throw std::runtime_error("Sampled ratio retry did not preserve its proposal.");
    }
  }

  std::array<EngineEvent, 3> events;
  const size_t event_count = engine.engine->Run(events);
  std::vector<int32_t> tokens;
  for (size_t index = 0; index < event_count; ++index) {
    if (events[index].flags & EngineEventFlagToken) {
      tokens.push_back(events[index].token);
    }
  }
  return tokens;
}

// Index of the first occurrence of `entry` in the trace, or -1 if absent.
int IndexOf(const CallTrace& trace, const std::string& entry) {
  auto it = std::find(trace.entries.begin(), trace.entries.end(), entry);
  return it == trace.entries.end() ? -1 : static_cast<int>(it - trace.entries.begin());
}

// Number of per-request elements (product of every non-batch axis) in a fixed-state tensor row.
size_t FixedRowElements(const OrtValue& value) {
  const auto shape = value.GetTensorTypeAndShapeInfo()->GetShape();
  size_t elements = 1;
  for (size_t axis = 1; axis < shape.size(); ++axis) {
    elements *= static_cast<size_t>(shape[axis]);
  }
  return elements;
}

// Asserts every element of one fixed-state input row equals `expected`. The composite tests run on
// CPU, so both direct bank views and fallback staging tensors are directly addressable.
void ExpectFixedInputRow(const FixedStateBinding& binding, size_t row, float expected) {
  const size_t row_elements = FixedRowElements(*binding.input);
  const auto* data = binding.input->GetTensorData<float>();
  for (size_t index = 0; index < row_elements; ++index) {
    EXPECT_FLOAT_EQ(data[row * row_elements + index], expected);
  }
}

// Fills one fixed-state output row with `value`, simulating a model writing its next state.
void FillFixedOutputRow(const FixedStateBinding& binding, size_t row, float value) {
  const size_t row_elements = FixedRowElements(*binding.output);
  auto* data = binding.output->GetTensorMutableData<float>();
  std::fill_n(data + row * row_elements, row_elements, value);
}

const FixedStateSlotSnapshot& FixedSlotFor(const FixedStatePoolSnapshot& snapshot,
                                           const void* request_id) {
  const auto slot = std::find_if(
      snapshot.slots.begin(), snapshot.slots.end(),
      [request_id](const FixedStateSlotSnapshot& candidate) {
        return candidate.request_id == request_id;
      });
  if (slot == snapshot.slots.end()) {
    throw std::logic_error("Fixed state slot was not found.");
  }
  return *slot;
}

class ExternalRequestReference {
 public:
  explicit ExternalRequestReference(Request& request) : request_{&request} {
    request_->ExternalAddRef();
  }

  ExternalRequestReference(const ExternalRequestReference&) = delete;
  ExternalRequestReference& operator=(const ExternalRequestReference&) = delete;

  ~ExternalRequestReference() {
    Release();
  }

  void Release() noexcept {
    if (request_) {
      request_->ExternalRelease();
      request_ = nullptr;
    }
  }

 private:
  Request* request_;
};

static_assert(noexcept(std::declval<Request&>().ExternalRelease()));
static_assert(
    noexcept(std::declval<ExternalRequestRaceProbe&>().ExternalRelease()));

// Row-selective post-processing failure. The scoring device is shared by every Request in the
// Engine, so each Search records the ordinal it was created with and only the selected one throws.
struct RequestPostProcessingControl {
  bool fail{};
  size_t target_search_index{};
  size_t next_search_index{};
};

class FailingPostProcessingSearch final : public GreedySearch_Cpu {
 public:
  FailingPostProcessingSearch(
      const GeneratorParams& params,
      std::shared_ptr<RequestPostProcessingControl> control)
      : GreedySearch_Cpu(params),
        control_{std::move(control)},
        search_index_{control_->next_search_index++} {}

  void ApplyRepetitionPenalty(float penalty) override {
    if (control_->fail && search_index_ == control_->target_search_index) {
      throw std::runtime_error("Injected request post-processing failure.");
    }
    GreedySearch_Cpu::ApplyRepetitionPenalty(penalty);
  }

 private:
  std::shared_ptr<RequestPostProcessingControl> control_;
  size_t search_index_;
};

class FailingPostProcessingDevice final : public DeviceInterface {
 public:
  FailingPostProcessingDevice(
      DeviceInterface& inner,
      std::shared_ptr<RequestPostProcessingControl> control)
      : inner_{inner}, control_{std::move(control)} {}

  DeviceType GetType() const override { return inner_.GetType(); }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    inner_.InitOrt(api, allocator);
  }
  Ort::Allocator& GetAllocator() override { return inner_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return inner_.GetMemoryInfo();
  }
  std::string GetExecutionProviderName() const override {
    return inner_.GetExecutionProviderName();
  }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return inner_.AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return inner_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return std::make_unique<FailingPostProcessingSearch>(params, control_);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return inner_.CreateBeam(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return inner_.CreateKeyValueCache(state);
  }
  void Synchronize() override { inner_.Synchronize(); }

 private:
  DeviceInterface& inner_;
  std::shared_ptr<RequestPostProcessingControl> control_;
};

class ThrowingStaticScheduler final : public Scheduler {
 public:
  explicit ThrowingStaticScheduler(std::shared_ptr<Model> model)
      : Scheduler{std::move(model)} {}

  void AddRequest(std::shared_ptr<Request> request) override {
    request_ = std::move(request);
  }

  void RemoveRequest(std::shared_ptr<Request> request) override {
    if (request_ == request) {
      request_.reset();
    }
  }

  ScheduledRequests Schedule() override {
    throw std::runtime_error("Injected static scheduler failure.");
  }

  bool HasPendingRequests() const override {
    return request_ != nullptr;
  }

 private:
  std::shared_ptr<Request> request_;
};

std::exception_ptr CaptureBadAllocInsteadOfStepError(
    StepOutcome,
    std::string) {
  return std::make_exception_ptr(std::bad_alloc{});
}

class EngineRunTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = LoadDummyDecoderModel();
    model_->config_->engine.dynamic_batching =
        Config::Engine::DynamicBatching{};
  }

  std::shared_ptr<Model> model_;
};

TEST_F(EngineRunTest, StaticAndDynamicCompletionPreserveTerminalEosIdentity) {
  for (const bool dynamic : {false, true}) {
    auto model = LoadDummyDecoderModel();
    model->config_->model.eos_token_id = {0, 2};
    for (const int32_t eos : {0, 2}) {
      SCOPED_TRACE(::testing::Message() << "dynamic " << dynamic << ", EOS " << eos);
      auto engine = dynamic
                        ? MakeDoublesEngine(model, /*capacity=*/1, /*forced_token=*/7)
                        : MakeStaticDoublesEngine(model, /*capacity=*/1, /*forced_token=*/7);
      const auto prompt = Prompt(10);
      auto request = CreateRequestWithPrompt(engine.engine, prompt);
      const auto token_event = RunOne(*engine.engine);
      ASSERT_EQ(token_event.flags, EngineEventFlagToken);
      EXPECT_EQ(token_event.token, 7);
      EXPECT_EQ(token_event.terminal_token_id, -1);

      engine.executor->SetForcedToken(eos);
      const auto completed = RunOne(*engine.engine);
      EXPECT_EQ(completed.flags, EngineEventFlagTurnFinished);
      EXPECT_EQ(completed.finish_reason, GenerationFinishReason::EosToken);
      EXPECT_EQ(completed.terminal_token_id, eos);
      EXPECT_EQ(completed.usage.prompt_tokens, prompt.size());
      EXPECT_EQ(completed.usage.generated_tokens, 1u);
      auto expected_tokens = prompt;
      expected_tokens.push_back(7);
      EXPECT_EQ(std::vector<int32_t>(request->TokensCpu().begin(), request->TokensCpu().end()),
                expected_tokens);
      EXPECT_EQ(request->CurrentSequenceLength(), expected_tokens.size());
      EXPECT_EQ(request->TurnGeneratedTokens(), 1u);
      request->Close();
    }
  }
}

TEST(EngineSnapshotCacheTest, PolicyPreservesLegacyDefaultsAndIsOwnedByTheEngine) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  auto& batching = *model->config_->engine.dynamic_batching;
  EXPECT_FALSE(batching.prefix_caching.has_value());
  auto no_budget = Engine::CreateDependencies(model);
  EXPECT_NE(no_budget.snapshot_cache, nullptr);
  batching.snapshot_cache.ram_bytes = 1024;
  auto implicit_enabled = Engine::CreateDependencies(model);
  EXPECT_NE(implicit_enabled.snapshot_cache, nullptr);
  batching.snapshot_cache.ram_bytes = 0;
  batching.snapshot_cache.explicitly_set = true;
  auto explicit_zero = Engine::CreateDependencies(model);
  EXPECT_EQ(explicit_zero.snapshot_cache, nullptr);
  batching.prefix_caching = false;
  batching.snapshot_cache.ram_bytes = 1024;
  auto disabled = Engine::CreateDependencies(model);
  EXPECT_EQ(disabled.snapshot_cache, nullptr);
  batching.prefix_caching = true;
  auto dependencies = Engine::CreateDependencies(model);
  ASSERT_NE(dependencies.snapshot_cache, nullptr);
  std::weak_ptr<PrefixSnapshotCache> policy = dependencies.snapshot_cache;
  {
    Engine engine{model, std::move(dependencies)};
    EXPECT_EQ(EngineRunTestAccess::SnapshotCache(engine), policy.lock().get());
  }
  EXPECT_TRUE(policy.expired());
  batching.max_snapshots = 0;
  auto no_snapshots = Engine::CreateDependencies(model);
  EXPECT_EQ(no_snapshots.snapshot_cache, nullptr);
}

TEST_F(EngineRunTest, ReleasesConsumedRestoreLeasesBeforeTheNextCapture) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_));
  auto first = std::make_shared<Dflash2PrefixCheckpoint>();
  auto second = std::make_shared<Dflash2PrefixCheckpoint>();
  std::weak_ptr<const Dflash2PrefixCheckpoint> first_lease = first;
  std::weak_ptr<const Dflash2PrefixCheckpoint> second_lease = second;
  std::array<std::shared_ptr<const Dflash2PrefixCheckpoint>, 2> held{first, second};
  EngineRunTestAccess::SetCheckpointFeeds(*engine.engine, held);
  first.reset();
  second.reset();
  held = {};
  EXPECT_FALSE(first_lease.expired());
  EXPECT_FALSE(second_lease.expired());

  EngineRunTestAccess::ReleaseConsumedCheckpoints(*engine.engine);
  EXPECT_TRUE(first_lease.expired());
  EXPECT_TRUE(second_lease.expired());
  EXPECT_FALSE(EngineRunTestAccess::HasCheckpointLease(*engine.engine, 0));
  EXPECT_FALSE(EngineRunTestAccess::HasCheckpointLease(*engine.engine, 1));
  EXPECT_EQ(EngineRunTestAccess::FeedFirstPosition(*engine.engine, 0), 8u);
}

TEST(ExternalRefCountedTest,
     DistinguishesNeverHeldHeldAbandonedAndReacquiredStates) {
  auto destroyed = std::make_shared<std::atomic<bool>>(false);
  auto probe = std::make_shared<ExternalRequestRaceProbe>(destroyed);

  EXPECT_FALSE(probe->ExternalReferencesAbandoned());
  probe->ExternalAddRef();
  EXPECT_FALSE(probe->ExternalReferencesAbandoned());
  probe->ExternalRelease();
  EXPECT_TRUE(probe->ExternalReferencesAbandoned());
  probe->ExternalAddRef();
  EXPECT_FALSE(probe->ExternalReferencesAbandoned());
  probe->ExternalRelease();
  EXPECT_TRUE(probe->ExternalReferencesAbandoned());
}

TEST(ExternalRefCountedTest,
     ConcurrentFinalReleaseAndReacquirePreserveOwnerLifetime) {
  auto destroyed = std::make_shared<std::atomic<bool>>(false);
  auto engine_owner =
      std::make_shared<ExternalRequestRaceProbe>(destroyed);
  auto* raw = engine_owner.get();
  raw->ExternalAddRef();

  TestBarrier transition_start{3};
  std::thread release_thread([raw, &transition_start] {
    transition_start.ArriveAndWait();
    raw->ExternalRelease();
  });
  std::thread reacquire_thread([engine_owner, &transition_start] {
    transition_start.ArriveAndWait();
    engine_owner->ExternalAddRef();
  });
  transition_start.ArriveAndWait();
  release_thread.join();
  reacquire_thread.join();

  EXPECT_FALSE(raw->ExternalReferencesAbandoned());
  EXPECT_FALSE(destroyed->load(std::memory_order_acquire));

  engine_owner.reset();
  EXPECT_FALSE(destroyed->load(std::memory_order_acquire));
  raw->ExternalRelease();
  EXPECT_TRUE(destroyed->load(std::memory_order_acquire));
}

TEST(EngineLifetimeTest, EngineRetainsModelForItsLifetime) {
  auto model = LoadSyntheticPagedModel();
  std::weak_ptr<Model> model_observer = model;
  auto engine = std::make_shared<Engine>(model);

  model.reset();
  EXPECT_FALSE(model_observer.expired());

  engine.reset();
  EXPECT_TRUE(model_observer.expired());
}

TEST(EngineLifetimeTest, DestroyingEngineReleasesCompositeCacheStorage) {
  auto model = LoadSyntheticCompositeModel();
  auto cache = std::make_shared<PagedCacheManager>(model);
  auto scheduler = Scheduler::Create(model, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model, cache, /*forced_token=*/5);
  EngineDependencies dependencies{
      cache, std::move(scheduler), std::move(executor)};
  auto engine = std::make_shared<Engine>(model, std::move(dependencies));
  auto first = CreateRequestWithPrompt(engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine, Prompt(20));

  EXPECT_EQ(RunOne(*engine).request, first);
  EXPECT_EQ(RunOne(*engine).request, second);
  ASSERT_EQ(cache->ResidentRequestCount(), 2u);
  ASSERT_TRUE(cache->FixedStateSnapshot().has_value());

  engine.reset();

  EXPECT_EQ(cache->ResidentRequestCount(), 0u);
  EXPECT_FALSE(cache->FixedStateSnapshot().has_value());
  EXPECT_EQ(first->status_, RequestStatus::Closed);
  EXPECT_EQ(second->status_, RequestStatus::Closed);
}

// One request: Run decodes the proposed batch exactly once, commits its cache allocation, and
// returns the request.
TEST_F(EngineRunTest, SingleRequestSchedulesThenDecodesThenReturns) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));

  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  ASSERT_TRUE(engine.engine->HasPendingRequests());

  auto ready = RunOne(*engine.engine);

  EXPECT_EQ(ready.request, request);
  EXPECT_TRUE(request->IsTurnComplete());
  EXPECT_EQ(engine.executor->decode_calls, 1);
  ASSERT_EQ(engine.executor->decoded_batch_sizes.size(), 1u);
  EXPECT_EQ(engine.executor->decoded_batch_sizes[0], 1u);

  const int allocate_at = IndexOf(*engine.trace, "Allocate");
  const int decode_at = IndexOf(*engine.trace, "Decode");
  ASSERT_GE(allocate_at, 0);
  ASSERT_GE(decode_at, 0);
  EXPECT_LT(decode_at, allocate_at);
  // EOS completes without a visible token, but its terminal ready notification is still published
  // exactly once.
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
}

// Several requests that all fit are decoded together in a single batch and returned by one bulk
// operation when caller capacity is sufficient.
TEST_F(EngineRunTest, FittingRequestsShareOneDecodeAndReturnAllEvents) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));

  // These test-only shared_ptr requests never acquire an external reference. Repeated Run
  // boundaries must not mistake them for abandoned public handles.
  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t seed : {10, 20, 30}) {
    auto prompt = Prompt(seed);
    auto request = CreateRequestWithPrompt(engine.engine, prompt);
    requests.push_back(request);
  }

  std::array<EngineEvent, 3> storage;
  const size_t event_count = engine.engine->Run(storage);
  ASSERT_EQ(event_count, storage.size());

  std::vector<std::shared_ptr<Request>> returned;
  for (const auto& event : storage) {
    returned.push_back(event.request);
  }
  auto sorted_requests = requests;
  std::sort(sorted_requests.begin(), sorted_requests.end());
  std::sort(returned.begin(), returned.end());
  EXPECT_EQ(returned, sorted_requests);
  for (const auto& request : requests) {
    EXPECT_TRUE(request->IsTurnComplete());
  }
  EXPECT_EQ(engine.executor->decode_calls, 1);
  ASSERT_EQ(engine.executor->decoded_batch_sizes.size(), 1u);
  EXPECT_EQ(engine.executor->decoded_batch_sizes[0], 3u);
  EXPECT_FALSE(engine.engine->HasPendingRequests());
}

TEST_F(EngineRunTest, CapacityOneExecutesOnceThenDrainsOverflow) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t seed : {10, 20, 30}) {
    auto prompt = Prompt(seed);
    requests.push_back(
        CreateRequestWithPrompt(engine.engine, prompt));
  }

  std::array<EngineEvent, 1> storage;
  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, requests[0]);
  EXPECT_EQ(engine.executor->decode_calls, 1);

  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, requests[1]);
  EXPECT_EQ(engine.executor->decode_calls, 1);

  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, requests[2]);
  EXPECT_EQ(engine.executor->decode_calls, 1);
}

TEST_F(EngineRunTest, RetainedEventsDrainWithoutExecutingIntoSpareCapacity) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t seed : {10, 20, 30}) {
    auto prompt = Prompt(seed);
    requests.push_back(
        CreateRequestWithPrompt(engine.engine, prompt));
  }

  std::array<EngineEvent, 1> first_storage;
  ASSERT_EQ(engine.engine->Run(first_storage), 1u);
  EXPECT_EQ(first_storage[0].request, requests[0]);
  EXPECT_EQ(engine.executor->decode_calls, 1);

  requests[0]->BeginTurn(
      std::array<int32_t, 1>{5}, std::optional<size_t>{1});

  std::array<EngineEvent, 4> drain_storage;
  ASSERT_EQ(engine.engine->Run(drain_storage), 2u);
  EXPECT_EQ(drain_storage[0].request, requests[1]);
  EXPECT_EQ(drain_storage[1].request, requests[2]);
  EXPECT_EQ(engine.executor->decode_calls, 1);
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  ASSERT_EQ(engine.engine->Run(drain_storage), 1u);
  EXPECT_EQ(drain_storage[0].request, requests[0]);
  EXPECT_EQ(engine.executor->decode_calls, 2);
}

TEST_F(EngineRunTest, CreateRequestReclaimsAbandonedTurnCompleteAtCapacity) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto first_prompt = Prompt(10);
  auto first = CreateEngineRequest(engine.engine);
  ExternalRequestReference first_external{*first};
  first->BeginTurn(first_prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);

  first_external.Release();

  auto second_prompt = Prompt(20);
  auto second = CreateEngineRequest(engine.engine);
  ExternalRequestReference second_external{*second};
  second->BeginTurn(second_prompt);

  EXPECT_EQ(first->status_, RequestStatus::Closed);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);

  EXPECT_EQ(RunOne(*engine.engine).request, second);
  EXPECT_EQ(second->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);

  second->Close();
  second_external.Release();
}

TEST_F(EngineRunTest, RunReclaimsAbandonedTurnCompleteBeforePlanningAtCapacity) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto first = CreateEngineRequest(engine.engine);
  auto second = CreateEngineRequest(engine.engine);
  ExternalRequestReference first_external{*first};
  ExternalRequestReference second_external{*second};
  first->BeginTurn(first_prompt);
  second->BeginTurn(second_prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(second->status_, RequestStatus::Assigned);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);
  first_external.Release();

  EXPECT_EQ(RunOne(*engine.engine).request, second);
  EXPECT_EQ(first->status_, RequestStatus::Closed);
  EXPECT_EQ(second->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
  EXPECT_EQ(engine.executor->decode_calls, 2);

  second->Close();
  second_external.Release();
}

TEST_F(EngineRunTest, RunPurgesAbandonedReadyAndQueuedRequestsExactlyOnce) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_));
  auto survivor_prompt = Prompt(10);
  auto ready_orphan_prompt = Prompt(20);
  auto queued_orphan_prompt = Prompt(30);
  auto survivor = CreateEngineRequest(engine.engine);
  auto ready_orphan = CreateEngineRequest(engine.engine);
  auto queued_orphan = CreateEngineRequest(engine.engine);
  ExternalRequestReference survivor_external{*survivor};
  ExternalRequestReference ready_orphan_external{*ready_orphan};
  ExternalRequestReference queued_orphan_external{*queued_orphan};
  survivor->BeginTurn(survivor_prompt);
  ready_orphan->BeginTurn(ready_orphan_prompt);
  queued_orphan->BeginTurn(queued_orphan_prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, survivor);
  ASSERT_EQ(survivor->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(ready_orphan->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(queued_orphan->status_, RequestStatus::Assigned);
  ASSERT_EQ(engine.cache->AllocatedCount(), 2u);

  ready_orphan_external.Release();
  queued_orphan_external.Release();
  ASSERT_EQ(engine.cache->deallocate_calls, 0);

  // Cleanup runs before Run can drain the orphan's ready notification or plan the queued orphan.
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  EXPECT_EQ(ready_orphan->status_, RequestStatus::Closed);
  EXPECT_EQ(queued_orphan->status_, RequestStatus::Closed);
  EXPECT_EQ(survivor->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.cache->deallocate_calls, 2);
  EXPECT_EQ(engine.executor->decode_calls, 1);

  // Closed requests were removed from Engine ownership, so another boundary cannot clean them twice.
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  EXPECT_EQ(engine.cache->deallocate_calls, 2);

  survivor->Close();
  survivor_external.Release();
}

TEST_F(EngineRunTest, ReacquiringExternalReferenceCancelsDeferredAbandonment) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference initial_external{*request};
  request->BeginTurn(prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  initial_external.Release();
  ExternalRequestReference reacquired_external{*request};

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.cache->deallocate_calls, 0);

  request->Close();
  reacquired_external.Release();
}

TEST_F(EngineRunTest, AbandonmentCleanupRetriesAfterDeallocationFailure) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference external{*request};
  request->BeginTurn(Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);

  external.Release();
  engine.cache->ThrowDeallocateFailureOnce();

  EXPECT_THROW(
      static_cast<void>(engine.engine->HasPendingRequests()),
      std::bad_alloc);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_EQ(engine.cache->deallocate_calls, 2);
}

TEST_F(EngineRunTest, AbandonmentInvariantFailureTerminalizesExecutableTurns) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, /*forced_token=*/5);
  auto abandoned = CreateEngineRequest(engine.engine);
  auto survivor = CreateEngineRequest(engine.engine);
  ExternalRequestReference abandoned_external{*abandoned};
  abandoned->BeginTurn(Prompt(10), std::optional<size_t>{2});
  survivor->BeginTurn(Prompt(20), std::optional<size_t>{2});

  std::array<EngineEvent, 2> tokens;
  ASSERT_EQ(engine.engine->Run(tokens), tokens.size());
  ASSERT_EQ(abandoned->status_, RequestStatus::Active);
  ASSERT_EQ(survivor->status_, RequestStatus::Active);

  abandoned_external.Release();
  engine.cache->ThrowDeallocateInvariantFailureOnce();
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  std::array<EngineEvent, 2> failures;
  ASSERT_EQ(engine.engine->Run(failures), 1u);
  EXPECT_EQ(failures[0].request, survivor);
  EXPECT_EQ(
      failures[0].flags,
      EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(
      failures[0].error_code,
      EngineErrorCode::EngineContractFailure);
  EXPECT_EQ(abandoned->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(survivor->status_, RequestStatus::TurnComplete);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, FatalScratchReleasesDrainedRequestEvents) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, /*forced_token=*/5);
  auto abandoned = CreateEngineRequest(engine.engine);
  auto retained_event_request = CreateEngineRequest(engine.engine);
  ExternalRequestReference abandoned_external{*abandoned};
  abandoned->BeginTurn(Prompt(10), std::optional<size_t>{2});
  const auto retained_turn =
      retained_event_request->BeginTurn(
          Prompt(20), std::optional<size_t>{2});

  ASSERT_EQ(RunOne(*engine.engine).request, abandoned);
  ASSERT_TRUE(retained_event_request->Cancel(retained_turn));
  std::weak_ptr<Request> retained_event_weak = retained_event_request;

  abandoned_external.Release();
  engine.cache->ThrowDeallocateInvariantFailureOnce();
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine.engine->Run(events), events.size());
  EXPECT_EQ(events[0].request, retained_event_request);
  EXPECT_EQ(events[0].flags, EngineEventFlagTurnFinished);
  EXPECT_EQ(
      events[0].finish_reason,
      GenerationFinishReason::Canceled);
  EXPECT_EQ(events[1].request, nullptr);
  EXPECT_EQ(events[1].flags, EngineEventFlagFailed);

  events.fill({});
  retained_event_request->Close();
  retained_event_request.reset();
  EXPECT_TRUE(retained_event_weak.expired());
}

TEST_F(EngineRunTest,
       AbandonmentInvariantFailureFromBeginTurnRetainsFatalEvents) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, /*forced_token=*/5);
  auto abandoned = CreateEngineRequest(engine.engine);
  auto survivor = CreateEngineRequest(engine.engine);
  auto boundary_request = CreateEngineRequest(engine.engine);
  ExternalRequestReference abandoned_external{*abandoned};
  abandoned->BeginTurn(Prompt(10), std::optional<size_t>{2});
  survivor->BeginTurn(Prompt(20), std::optional<size_t>{2});

  std::array<EngineEvent, 2> tokens;
  ASSERT_EQ(engine.engine->Run(tokens), tokens.size());
  abandoned_external.Release();
  engine.cache->ThrowDeallocateInvariantFailureOnce();

  try {
    boundary_request->BeginTurn(Prompt(30));
    FAIL() << "Expected abandonment cleanup to poison the Engine.";
  } catch (const EngineStepError& error) {
    EXPECT_EQ(
        error.Outcome().kind,
        StepOutcomeKind::ExecutionContractFailure);
  }
  EXPECT_EQ(boundary_request->status_, RequestStatus::Unassigned);

  std::array<EngineEvent, 2> failures;
  ASSERT_EQ(engine.engine->Run(failures), 1u);
  EXPECT_EQ(failures[0].request, survivor);
  EXPECT_EQ(
      failures[0].flags,
      EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(
      failures[0].error_code,
      EngineErrorCode::EngineContractFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest,
       ConcurrentFinalReleaseAndReacquireCancelsRequestAbandonment) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  request->ExternalAddRef();
  request->BeginTurn(Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  TestBarrier transition_start{3};
  std::thread release_thread([request, &transition_start] {
    transition_start.ArriveAndWait();
    request->ExternalRelease();
  });
  std::thread reacquire_thread([request, &transition_start] {
    transition_start.ArriveAndWait();
    request->ExternalAddRef();
  });
  transition_start.ArriveAndWait();
  release_thread.join();
  reacquire_thread.join();

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.cache->deallocate_calls, 0);

  request->Close();
  request->ExternalRelease();
}

TEST_F(EngineRunTest, BeginTurnRejectsUndrainedReadyNotificationWithoutMutation) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_EQ(engine.executor->decode_calls, 1);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(second->status_, RequestStatus::TurnComplete);

  const auto before = second->Snapshot();
  const std::vector<int32_t> continuation{5, 6};
  try {
    second->BeginTurn(continuation);
    FAIL() << "Expected BeginTurn to reject the undrained ready notification.";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("Engine::Run()"), std::string::npos);
  }

  const auto rejected = second->Snapshot();
  EXPECT_EQ(rejected.status, before.status);
  EXPECT_EQ(rejected.current_sequence_length, before.current_sequence_length);
  EXPECT_EQ(rejected.processed_sequence_length, before.processed_sequence_length);

  EXPECT_EQ(RunOne(*engine.engine).request, second);
  EXPECT_EQ(engine.executor->decode_calls, 1);

  EXPECT_NO_THROW(second->BeginTurn(continuation));
  const auto continued = second->Snapshot();
  EXPECT_EQ(continued.status, RequestStatus::Assigned);
  EXPECT_EQ(continued.current_sequence_length,
            before.current_sequence_length + static_cast<int64_t>(continuation.size()));
}

TEST_F(EngineRunTest, ContinuedUnreadOutputPreservesOrder) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);

  auto event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  EXPECT_EQ(event.token, 5);

  engine.executor->SetForcedToken(6);
  event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  EXPECT_EQ(event.token, 6);
  engine.executor->SetForcedToken(7);
  event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  EXPECT_EQ(event.token, 7);
  engine.executor->SetForcedToken(EosToken(*model_));
  event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  const std::vector<int32_t> continuation{8, 9};
  request->BeginTurn(continuation);
  engine.executor->SetForcedToken(10);
  event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  EXPECT_EQ(event.token, 10);

  engine.executor->SetForcedToken(EosToken(*model_));
  event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);
}

TEST_F(EngineRunTest, PerTurnBudgetsPublishOneTerminalNotificationAcrossContinuations) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, /*forced_token=*/5);
  const auto prompt = Prompt(10);
  auto request = CreateEngineRequest(
      engine.engine, /*max_session_tokens=*/prompt.size() + 9);

  const auto run_turn = [&](std::span<const int32_t> input,
                            size_t max_generated_tokens) {
    request->BeginTurn(
        input,
        std::optional<size_t>{max_generated_tokens});

    size_t terminal_notifications = 0;
    while (!request->IsTurnComplete()) {
      auto event = RunOne(*engine.engine);
      ASSERT_EQ(event.request, request);
      if ((event.flags & EngineEventFlagTurnFinished) != 0) {
        ++terminal_notifications;
      }
    }

    EXPECT_EQ(terminal_notifications, 1u);
    EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  };

  run_turn(prompt, /*max_generated_tokens=*/2);
  const std::vector<int32_t> second_input{6};
  run_turn(second_input, /*max_generated_tokens=*/1);
  const std::vector<int32_t> third_input{7};
  run_turn(third_input, /*max_generated_tokens=*/1);

  request->Close();
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
}

// Under capacity backpressure Run decodes only the requests that fit, then forms a fresh batch for
// the deferred request on a later run -- one decode per internal cycle, never an over-capacity run.
//
// These test requests use only internal shared_ptrs and have never had public handles, so they are
// not abandoned automatically. A finished request keeps its slot until explicitly removed. With
// capacity for two requests, the third is admitted only after a completed request has been removed.
// The assertions pin both halves of that contract -- the slot is still held when the request is
// handed back, and it is released exactly at removal.
TEST_F(EngineRunTest, BackpressureFormsAFreshBatchAcrossRuns) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_));

  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t seed : {10, 20, 30}) {
    auto prompt = Prompt(seed);
    auto request = CreateRequestWithPrompt(engine.engine, prompt);
    requests.push_back(request);
  }

  std::vector<std::shared_ptr<Request>> returned;
  int removals = 0;
  for (auto event = RunOne(*engine.engine);
       event.flags != EngineEventFlagNone;
       event = RunOne(*engine.engine)) {
    auto ready = event.request;
    // The fixture's executor forces end-of-stream, so every request Run hands back is finished.
    EXPECT_TRUE(ready->IsTurnComplete());
    // The finished request still owns its cache slot: nothing is reclaimed implicitly.
    EXPECT_EQ(engine.cache->deallocate_calls, removals);
    returned.push_back(ready);

    ready->Close();
    ++removals;
    EXPECT_EQ(engine.cache->deallocate_calls, removals);
  }

  EXPECT_EQ(returned.size(), 3u);
  auto sorted_requests = requests;
  std::sort(sorted_requests.begin(), sorted_requests.end());
  std::sort(returned.begin(), returned.end());
  EXPECT_EQ(returned, sorted_requests);
  for (const auto& request : requests) {
    EXPECT_EQ(request->status_, RequestStatus::Closed);
  }
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  ASSERT_EQ(engine.executor->decoded_batch_sizes.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_batch_sizes[0], 2u);
  EXPECT_EQ(engine.executor->decoded_batch_sizes[1], 1u);
}

// With nothing queued, Run reports no work and returns cleanly.
TEST_F(EngineRunTest, RunWithNoRequestsReturnsNull) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
  EXPECT_EQ(engine.executor->decode_calls, 0);
}

TEST_F(EngineRunTest, ZeroCapacityValidatesOwnerThreadWithoutReclaimingOrProgressing) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  ExternalRequestReference public_handle{*request};
  public_handle.Release();

  std::exception_ptr off_thread_error;
  std::thread off_owner_thread([&] {
    try {
      static_cast<void>(engine.engine->Run({}));
    } catch (...) {
      off_thread_error = std::current_exception();
    }
  });
  off_owner_thread.join();

  ASSERT_NE(off_thread_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_error),
               std::runtime_error);
  EXPECT_EQ(request->status_, RequestStatus::Assigned);
  EXPECT_EQ(engine.executor->decode_calls, 0);

  EXPECT_EQ(engine.engine->Run({}), 0u);
  EXPECT_EQ(request->status_, RequestStatus::Assigned);
  EXPECT_EQ(engine.executor->decode_calls, 0);

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
}

TEST_F(EngineRunTest, HasPendingRequestsReclaimsPubliclyDestroyedUnassignedRequest) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference public_handle{*request};

  public_handle.Release();

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
  EXPECT_EQ(engine.executor->decode_calls, 0);
}

TEST_F(EngineRunTest, OffThreadFinalReleaseBeforeBeginTurnDefersDestructionToOwnerThread) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference public_handle{*request};
  std::weak_ptr<Request> request_lifetime = request;
  request.reset();

  std::thread final_release([&] {
    public_handle.Release();
  });
  final_release.join();

  // The Engine's strong tracking reference keeps Search and other runtime state alive until an
  // owner-thread boundary performs reclamation.
  EXPECT_FALSE(request_lifetime.expired());
  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_TRUE(request_lifetime.expired());
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
}

TEST_F(EngineRunTest, OffThreadFinalReleaseDoesNotKeepDestroyedEngineAlive) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference public_handle{*request};
  std::weak_ptr<Engine> engine_lifetime = engine.engine;

  engine.engine.reset();
  EXPECT_TRUE(engine_lifetime.expired());

  std::thread final_release([&] {
    public_handle.Release();
  });
  final_release.join();
}

TEST_F(EngineRunTest, HasPendingRequestsReclaimsPubliclyDestroyedQueuedRequest) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  ExternalRequestReference public_handle{*request};

  public_handle.Release();

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
  EXPECT_EQ(engine.executor->decode_calls, 0);
}

TEST_F(EngineRunTest, HasPendingRequestsValidatesOwnerThreadBeforeReclamation) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  ExternalRequestReference public_handle{*request};
  public_handle.Release();

  std::exception_ptr off_thread_error;
  std::thread off_owner_thread([&] {
    try {
      static_cast<void>(engine.engine->HasPendingRequests());
    } catch (...) {
      off_thread_error = std::current_exception();
    }
  });
  off_owner_thread.join();

  ASSERT_NE(off_thread_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_error),
               std::runtime_error);
  EXPECT_EQ(request->status_, RequestStatus::Assigned);

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
}

TEST_F(EngineRunTest, HasPendingRequestsReclaimsPubliclyDestroyedActiveResidentRequest) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  ExternalRequestReference public_handle{*request};
  engine.cache->Allocate({request});
  request->Schedule();
  ASSERT_EQ(request->status_, RequestStatus::Active);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);

  public_handle.Release();

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
  EXPECT_EQ(engine.executor->decode_calls, 0);
}

TEST_F(EngineRunTest, HasPendingRequestsPurgesDestroyedTurnCompleteEventWithoutAffectingPeer) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_));
  auto survivor = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  auto abandoned = CreateRequestWithPrompt(
      engine.engine, Prompt(20));
  ExternalRequestReference survivor_handle{*survivor};
  ExternalRequestReference abandoned_handle{*abandoned};

  ASSERT_EQ(RunOne(*engine.engine).request, survivor);
  ASSERT_EQ(survivor->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(abandoned->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(engine.cache->AllocatedCount(), 2u);

  abandoned_handle.Release();

  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(abandoned->status_, RequestStatus::Closed);
  EXPECT_EQ(survivor->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.cache->deallocate_calls, 1);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);

  survivor->BeginTurn(std::array<int32_t, 1>{5},
                      std::optional<size_t>{1});
  EXPECT_TRUE(engine.engine->HasPendingRequests());
  EXPECT_EQ(RunOne(*engine.engine).request, survivor);
  EXPECT_EQ(survivor->status_, RequestStatus::TurnComplete);

  survivor->Close();
  survivor_handle.Release();
}

TEST_F(EngineRunTest, DestroyingEngineClosesRequestWhosePublicHandleSurvives) {
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/8);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  EngineDependencies dependencies{
      cache, std::move(scheduler), std::move(executor)};
  auto engine = std::make_shared<Engine>(
      model_, std::move(dependencies));
  auto request = CreateRequestWithPrompt(
      engine, Prompt(10));
  ExternalRequestReference public_request{*request};
  ASSERT_EQ(RunOne(*engine).request, request);
  ASSERT_EQ(cache->AllocatedCount(), 1u);
  ASSERT_EQ(request->status_, RequestStatus::Active);

  engine.reset();

  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(cache->AllocatedCount(), 0u);
  EXPECT_EQ(cache->deallocate_calls, 1);
  EXPECT_NO_THROW(public_request.Release());
}

// The static Engine sizes its cache from the longest request's MaxSessionTokens() and consults the device KV
// block size. The dummy decoder declares a fixed present sequence length, so the buffer must not be padded,
// and the request limits stay unchanged either way.
TEST(StaticCacheManagerTest, AllocateKeepsGraphFixedCacheUnpaddedWithDeviceBlockSize) {
  class BlockSizeDevice final : public DeviceInterface {
   public:
    BlockSizeDevice(Model& model, size_t block_size)
        : model_{model}, inner_{*model.p_device_kvcache_}, block_size_{block_size} {
      model_.p_device_kvcache_ = this;
    }
    BlockSizeDevice(const BlockSizeDevice&) = delete;
    BlockSizeDevice& operator=(const BlockSizeDevice&) = delete;
    ~BlockSizeDevice() { model_.p_device_kvcache_ = &inner_; }

    DeviceType GetType() const override { return inner_.GetType(); }
    void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override { inner_.InitOrt(api, allocator); }
    Ort::Allocator& GetAllocator() override { return inner_.GetAllocator(); }
    std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return inner_.GetMemoryInfo(); }
    std::string GetExecutionProviderName() const override { return inner_.GetExecutionProviderName(); }
    std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override { return inner_.AllocateBase(size); }
    std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
      return inner_.WrapMemoryBase(memory, size);
    }
    std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override { return inner_.CreateGreedy(params); }
    std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override { return inner_.CreateBeam(params); }
    std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
      return inner_.CreateKeyValueCache(state);
    }
    size_t GetKeyValueCacheBlockSize(const Config::SessionOptions& /*session_options*/) const override {
      ++block_size_queries_;
      return block_size_;
    }
    void Synchronize() override { inner_.Synchronize(); }

    size_t BlockSizeQueries() const { return block_size_queries_; }

   private:
    Model& model_;
    DeviceInterface& inner_;
    size_t block_size_;
    mutable size_t block_size_queries_{};
  };

  for (const size_t block_size : {size_t{0}, size_t{16}}) {
    SCOPED_TRACE(block_size);
    auto config = CreateConfig(
        GetOrtEnv(), MODEL_PATH "engine/dummy-decoder", nullptr, R"({"model":{"type":"llama"}})");
    config->engine.dynamic_batching.reset();
    config->model.decoder.sliding_window.reset();
    config->search.past_present_share_buffer = true;
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    BlockSizeDevice device{*model, block_size};

    auto engine = std::make_shared<Engine>(model);
    auto longest = CreateEngineRequest(engine, 20);
    auto shorter = CreateEngineRequest(engine, 12);
    longest->BeginTurn(std::array<int32_t, 3>{2, 3, 4}, std::optional<size_t>{1});
    shorter->BeginTurn(std::array<int32_t, 2>{5, 6}, std::optional<size_t>{1});

    StaticCacheManager cache{model};
    std::vector<std::shared_ptr<Request>> batch{longest, shorter};
    ASSERT_TRUE(cache.CanAllocate(batch));
    cache.Allocate(batch);

    EXPECT_GT(device.BlockSizeQueries(), 0U);
    ASSERT_NE(cache.Cache(), nullptr);
    ASSERT_FALSE(cache.Cache()->outputs_.empty());
    for (const auto* present : cache.Cache()->outputs_) {
      const auto shape = present->GetTensorTypeAndShapeInfo()->GetShape();
      ASSERT_EQ(shape.size(), 4U);
      EXPECT_EQ(shape[0], 2);
      EXPECT_EQ(shape[2], 20);
    }
    EXPECT_EQ(longest->MaxSessionTokens(), 20U);
    EXPECT_EQ(shorter->MaxSessionTokens(), 12U);
  }
}

TEST_F(EngineRunTest, StaticBatchingPreservesOrderingAndReusesResidentContinuation) {
  model_->config_->engine.dynamic_batching.reset();
  auto trace = std::make_shared<CallTrace>();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, trace, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5, trace);
  auto* cache_observer = cache.get();
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine);
  request->BeginTurn(prompt, std::optional<size_t>{1});

  EXPECT_EQ(RunOne(*engine).request, request);
  EXPECT_EQ(executor_observer->decode_calls, 1);
  EXPECT_LT(IndexOf(*trace, "Allocate"), IndexOf(*trace, "Decode"));

  const int allocations_before = cache_observer->allocate_calls;
  const std::vector<int32_t> continuation{5, 6};
  request->BeginTurn(continuation, std::optional<size_t>{1});
  ASSERT_EQ(request->status_, RequestStatus::Assigned);

  EXPECT_EQ(RunOne(*engine).request, request);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(executor_observer->decode_calls, 2);
  EXPECT_EQ(cache_observer->allocate_calls, allocations_before);
}

TEST_F(EngineRunTest, StaticSingleRowRewindReleasesAndReplaysContiguousCache) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<StaticCacheManager>(model_);
  auto* cache_observer = cache.get();
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{
      cache, std::move(scheduler), std::move(executor)};
  auto engine =
      std::make_shared<Engine>(model_, std::move(dependencies));
  const auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine);
  request->BeginTurn(prompt, std::optional<size_t>{2});

  while (!request->IsTurnComplete()) {
    ASSERT_EQ(RunOne(*engine).request, request);
  }
  ASSERT_EQ(cache_observer->ResidentRequestCount(), 1u);
  ASSERT_EQ(request->CurrentSequenceLength(),
            static_cast<int64_t>(prompt.size() + 2));

  const int64_t retained_length = request->CurrentSequenceLength();
  const uint64_t discarded_turn =
      request->BeginTurn(
          std::array<int32_t, 1>{7}, std::optional<size_t>{1});
  ASSERT_EQ(RunOne(*engine).request, request);
  ASSERT_TRUE(request->IsTurnComplete());

  request->RewindToStartOfTurn(discarded_turn);

  EXPECT_EQ(request->CurrentSequenceLength(), retained_length);
  EXPECT_EQ(request->ProcessedSequenceLength(), 0);
  EXPECT_EQ(request->CurrentTurnId(), discarded_turn);
  EXPECT_EQ(cache_observer->ResidentRequestCount(), 0u);
  EXPECT_FALSE(engine->HasPendingRequests());

  executor_observer->SetForcedToken(6);
  const std::array<int32_t, 1> continuation{8};
  EXPECT_EQ(
      request->BeginTurn(
          continuation, std::optional<size_t>{1}),
      3u);
  const auto continued = RunOne(*engine);
  EXPECT_EQ(continued.request, request);
  EXPECT_EQ(continued.token, 6);
  EXPECT_NE(continued.flags & EngineEventFlagTurnFinished, 0u);
  EXPECT_EQ(request->CurrentSequenceLength(),
            static_cast<int64_t>(
                retained_length + continuation.size() + 1));
  EXPECT_EQ(request->ProcessedSequenceLength(),
            static_cast<int64_t>(
                retained_length + continuation.size()));
  EXPECT_EQ(cache_observer->ResidentRequestCount(), 1u);
}

TEST_F(EngineRunTest, StaticMultiRowRewindIsRejectedWithoutMutation) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, nullptr,
      /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  EngineDependencies dependencies{
      cache, std::move(scheduler), std::move(executor)};
  auto engine =
      std::make_shared<Engine>(model_, std::move(dependencies));
  auto first = CreateEngineRequest(engine);
  auto second = CreateEngineRequest(engine);
  first->BeginTurn(Prompt(10), std::optional<size_t>{1});
  second->BeginTurn(Prompt(20), std::optional<size_t>{1});

  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine->Run(events), 2u);
  ASSERT_TRUE(first->IsTurnComplete());
  ASSERT_TRUE(second->IsTurnComplete());
  ASSERT_EQ(cache->ResidentRequestCount(), 2u);
  const auto before = first->Snapshot();

  EXPECT_THROW(first->RewindToStartOfTurn(1), std::runtime_error);

  const auto after = first->Snapshot();
  EXPECT_EQ(after.current_sequence_length,
            before.current_sequence_length);
  EXPECT_EQ(after.processed_sequence_length,
            before.processed_sequence_length);
  EXPECT_EQ(cache->ResidentRequestCount(), 2u);
}

TEST_F(EngineRunTest, StaticBatchReturnsAllRowEventsWhenCapacitySuffices) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto first = CreateEngineRequest(engine);
  auto second = CreateEngineRequest(engine);
  first->BeginTurn(Prompt(10), std::optional<size_t>{1});
  second->BeginTurn(Prompt(20), std::optional<size_t>{1});

  std::array<EngineEvent, 2> storage;
  ASSERT_EQ(engine->Run(storage), storage.size());
  EXPECT_EQ(storage[0].request, first);
  EXPECT_EQ(storage[1].request, second);
  EXPECT_EQ(executor_observer->decode_calls, 1);
  EXPECT_EQ(storage[0].flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(storage[1].flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
}

TEST_F(EngineRunTest, StaticCloseLogicallyRemovesActiveRowWhilePeerContinues) {
  model_->config_->engine.dynamic_batching.reset();
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto cache = std::make_shared<StaticCacheManager>(model_);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, filler);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto first = CreateEngineRequest(engine);
  auto second = CreateEngineRequest(engine);
  first->BeginTurn(Prompt(10), std::optional<size_t>{2});
  second->BeginTurn(Prompt(20), std::optional<size_t>{2});

  // Capacity one retains the second row's first token event inside the Engine.
  ASSERT_EQ(RunOne(*engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::Active);
  ASSERT_EQ(second->status_, RequestStatus::Active);
  ASSERT_EQ(executor_observer->decode_calls, 1);
  ASSERT_EQ(cache->ResidentRequestCount(), 2u);
  const int64_t closed_length = second->CurrentSequenceLength();
  const int64_t closed_processed = second->ProcessedSequenceLength();
  const size_t closed_generated = second->TurnGeneratedTokens();
  const int searches_while_resident = LeakChecked<Search>::Count();

  EXPECT_NO_THROW(second->Close());
  EXPECT_EQ(second->status_, RequestStatus::Closed);
  EXPECT_TRUE(second->BelongsTo(*engine));
  EXPECT_EQ(cache->ResidentRequestCount(), 2u);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_while_resident);

  // Close purged the retained event, so Run executes the next batch step instead of returning the
  // closed row. Only the peer samples and publishes an event.
  const auto peer_event = RunOne(*engine);
  EXPECT_EQ(peer_event.request, first);
  EXPECT_EQ(peer_event.flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(executor_observer->decode_calls, 2);
  EXPECT_EQ(first->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(second->status_, RequestStatus::Closed);
  EXPECT_EQ(second->CurrentSequenceLength(), closed_length);
  EXPECT_EQ(second->ProcessedSequenceLength(), closed_processed);
  EXPECT_EQ(second->TurnGeneratedTokens(), closed_generated);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_while_resident);

  // New work recycles the all-terminal static batch. The Engine completes the retained close on
  // its owner thread before executing the replacement row, leaving only a lightweight tombstone.
  auto replacement = CreateEngineRequest(engine);
  replacement->BeginTurn(Prompt(30), std::optional<size_t>{1});
  const int searches_before_recycle = LeakChecked<Search>::Count();
  EXPECT_EQ(RunOne(*engine).request, replacement);
  EXPECT_FALSE(second->BelongsTo(*engine));
  EXPECT_FALSE(cache->IsResident(second));
  EXPECT_EQ(cache->ResidentRequestCount(), 1u);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_before_recycle - 1);
}

TEST_F(EngineRunTest, StaticAbandonmentLogicallyRemovesActiveRowAtNextBoundary) {
  model_->config_->engine.dynamic_batching.reset();
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto cache = std::make_shared<StaticCacheManager>(model_);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, filler);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto first = CreateEngineRequest(engine);
  auto second = CreateEngineRequest(engine);
  ExternalRequestReference second_handle{*second};
  first->BeginTurn(Prompt(10), std::optional<size_t>{2});
  second->BeginTurn(Prompt(20), std::optional<size_t>{2});

  // Capacity one retains the second row's first token event inside the Engine.
  ASSERT_EQ(RunOne(*engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::Active);
  ASSERT_EQ(second->status_, RequestStatus::Active);
  ASSERT_EQ(executor_observer->decode_calls, 1);
  const int64_t closed_length = second->CurrentSequenceLength();
  const int64_t closed_processed = second->ProcessedSequenceLength();
  const size_t closed_generated = second->TurnGeneratedTokens();
  const int searches_while_resident = LeakChecked<Search>::Count();

  second_handle.Release();
  EXPECT_TRUE(engine->HasPendingRequests());
  EXPECT_EQ(second->status_, RequestStatus::Closed);
  EXPECT_TRUE(second->BelongsTo(*engine));
  EXPECT_EQ(cache->ResidentRequestCount(), 2u);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_while_resident);

  // The abandonment boundary purged the retained event. Only the peer advances and publishes.
  const auto peer_event = RunOne(*engine);
  EXPECT_EQ(peer_event.request, first);
  EXPECT_EQ(peer_event.flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(executor_observer->decode_calls, 2);
  EXPECT_EQ(first->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(second->status_, RequestStatus::Closed);
  EXPECT_EQ(second->CurrentSequenceLength(), closed_length);
  EXPECT_EQ(second->ProcessedSequenceLength(), closed_processed);
  EXPECT_EQ(second->TurnGeneratedTokens(), closed_generated);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_while_resident);

  auto replacement = CreateEngineRequest(engine);
  replacement->BeginTurn(Prompt(30), std::optional<size_t>{1});
  const int searches_before_recycle = LeakChecked<Search>::Count();
  EXPECT_EQ(RunOne(*engine).request, replacement);
  EXPECT_FALSE(second->BelongsTo(*engine));
  EXPECT_FALSE(cache->IsResident(second));
  EXPECT_EQ(cache->ResidentRequestCount(), 1u);
  EXPECT_EQ(LeakChecked<Search>::Count(), searches_before_recycle - 1);
}

TEST_F(EngineRunTest, StaticExecutionFailureTerminatesRequestsAndMarksEngineUnhealthy) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, EosToken(*model_));
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto request = CreateRequestWithPrompt(engine, Prompt(10));
  executor_observer->SetNextFailure(ScriptedExecutionFailure::Fatal);

  const auto failure = RunOne(*engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.turn_id, request->CurrentTurnId());
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.finish_reason, GenerationFinishReason::Failed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineExecutionFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine)), EngineStepError);

  EXPECT_EQ(executor_observer->decode_calls, 1);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->FinishReason(), GenerationFinishReason::Failed);
  EXPECT_FALSE(engine->HasPendingRequests());
}

TEST_F(EngineRunTest, StaticHasPendingClosesAbandonedResidentWithoutIndividualDeallocation) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/1, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, EosToken(*model_));
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));
  auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine);
  ExternalRequestReference external{*request};
  request->BeginTurn(prompt);

  ASSERT_EQ(RunOne(*engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(cache->AllocatedCount(), 1u);
  external.Release();

  EXPECT_FALSE(engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(executor_observer->decode_calls, 1);
  EXPECT_EQ(cache->AllocatedCount(), 1u);
  EXPECT_EQ(cache->deallocate_calls, 0);

  // A static row is logically closed once but remains physically resident until batch recycling.
  EXPECT_EQ(RunOne(*engine).flags, EngineEventFlagNone);
  EXPECT_EQ(cache->deallocate_calls, 0);
}

TEST_F(EngineRunTest, StaticContinuationFailsAfterBatchRecycling) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<StaticCacheManager>(model_);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, EosToken(*model_));
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));

  auto first_prompt = Prompt(10);
  auto first = CreateRequestWithPrompt(engine, first_prompt);
  ASSERT_EQ(RunOne(*engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);

  auto second_prompt = Prompt(20);
  auto second = CreateRequestWithPrompt(engine, second_prompt);
  for (int run = 0; run < 2 && cache->IsResident(first); ++run) {
    ASSERT_NE(RunOne(*engine).flags, EngineEventFlagNone);
  }
  ASSERT_FALSE(cache->IsResident(first));

  const std::vector<int32_t> continuation{5, 6};
  EXPECT_THROW(first->BeginTurn(continuation), std::runtime_error);
  EXPECT_EQ(first->status_, RequestStatus::TurnComplete);
}

TEST_F(EngineRunTest, StaticContinuationRejectsMultiRowBatchAfterPeerCloses) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, EosToken(*model_));
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));

  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto first = CreateRequestWithPrompt(engine, first_prompt);
  auto second = CreateRequestWithPrompt(engine, second_prompt);
  ASSERT_EQ(RunOne(*engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(second->status_, RequestStatus::TurnComplete);

  second->Close();
  ASSERT_EQ(second->status_, RequestStatus::Closed);
  const std::vector<int32_t> continuation{5, 6};
  EXPECT_THROW(first->BeginTurn(continuation), std::runtime_error);
  EXPECT_EQ(first->status_, RequestStatus::TurnComplete);
}

TEST_F(EngineRunTest, StaticCacheOnlyWindowedKvAdmitsSingleRowAndRejectsUnsupportedSetups) {
  using Generators::test::kCacheOnlyWindowedKvGraph;

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  ScopedDir pkg{std::filesystem::temp_directory_path() / "ortgenai_engine_static_cache_only_kv"};
  std::error_code ec;
  std::filesystem::remove_all(pkg.path, ec);
  std::filesystem::create_directories(pkg.path);
  {
    std::ofstream model_out(pkg.path / "backbone.onnx", std::ios::binary);
    model_out.write(reinterpret_cast<const char*>(kCacheOnlyWindowedKvGraph),
                    sizeof(kCacheOnlyWindowedKvGraph));
  }
  {
    std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
    cfg_out << R"({
  "model": {
    "type": "llama",
    "vocab_size": 16,
    "context_length": 16,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "filename": "backbone.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 8,
        "pad_value": 0,
        "alignment": "right",
        "slide_key_value_cache": true,
        "slide_inputs": false
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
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
  "search": { "do_sample": false, "max_length": 16 }
})";
  }

  // Unsupported setups are rejected before scheduling.
  {
    auto slide_inputs_model = CreateModel(GetOrtEnv(), pkg.path.string().c_str());
    slide_inputs_model->config_->model.decoder.sliding_window->slide_inputs = true;
    EXPECT_THROW(Engine{slide_inputs_model}, std::runtime_error);

    auto short_ctx_model = CreateModel(GetOrtEnv(), pkg.path.string().c_str());
    short_ctx_model->config_->model.context_length = 12;
    EXPECT_THROW(Engine{short_ctx_model}, std::runtime_error);

    auto float_kv_cfg = CreateConfig(
        GetOrtEnv(), MODEL_PATH "engine/dummy-decoder", nullptr, R"({"model":{"type":"llama"}})");
    float_kv_cfg->engine.dynamic_batching.reset();
    float_kv_cfg->model.decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
    float_kv_cfg->model.decoder.sliding_window->window_size = 4;
    float_kv_cfg->model.decoder.sliding_window->slide_inputs = false;
    float_kv_cfg->model.decoder.sliding_window->slide_key_value_cache = true;
    auto float_kv_model = CreateModel(GetOrtEnv(), std::move(float_kv_cfg));
    try {
      Engine unsupported_engine{float_kv_model};
      FAIL() << "Expected WindowedKeyValueCache float KV model to be rejected";
    } catch (const std::runtime_error& err) {
      EXPECT_NE(std::string(err.what()).find("WindowedKeyValueCache"), std::string::npos)
          << err.what();
    }
  }

  // Provider-managed sliding caches (e.g. NvTensorRtRtx / EpManagedSlidingKeyValueCache, where
  // slide_key_value_cache is true while UsesNonRewindableWindowedKeyValueCache is false) must
  // still initialize in static Engine and allocate the provider's sliding KV cache across batches.
  {
    class ProviderManagedSlidingDevice final : public DeviceInterface {
     public:
      explicit ProviderManagedSlidingDevice(Model& model)
          : model_{model}, inner_{*model.p_device_kvcache_} {
        model_.p_device_kvcache_ = this;
      }
      ProviderManagedSlidingDevice(const ProviderManagedSlidingDevice&) = delete;
      ProviderManagedSlidingDevice& operator=(const ProviderManagedSlidingDevice&) = delete;
      ~ProviderManagedSlidingDevice() { model_.p_device_kvcache_ = &inner_; }

      size_t CreateCount() const { return create_count_; }

      DeviceType GetType() const override { return inner_.GetType(); }
      void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
        inner_.InitOrt(api, allocator);
      }
      Ort::Allocator& GetAllocator() override { return inner_.GetAllocator(); }
      std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
        return inner_.GetMemoryInfo();
      }
      std::string GetExecutionProviderName() const override {
        return inner_.GetExecutionProviderName();
      }
      std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
        return inner_.AllocateBase(size);
      }
      std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
        return inner_.WrapMemoryBase(memory, size);
      }
      std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
        return inner_.CreateGreedy(params);
      }
      std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
        return inner_.CreateBeam(params);
      }
      std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
        ++create_count_;
        return CreateStandardKeyValueCache(state);
      }
      int GetWindowedKeyValueCacheSize(const Config::Model::Decoder& decoder,
                                       const Config::Search& /*search*/,
                                       int max_length) const override {
        if (!decoder.sliding_window.has_value() || decoder.sliding_window->window_size <= 0) {
          return 0;
        }
        return std::min(max_length, decoder.sliding_window->window_size);
      }
      bool UsesNonRewindableWindowedKeyValueCache(
          const Config::Model::Decoder& /*decoder*/) const override {
        return false;
      }
      void Synchronize() override { inner_.Synchronize(); }

     private:
      Model& model_;
      DeviceInterface& inner_;
      size_t create_count_{};
    };

    auto ep_sliding_cfg = CreateConfig(
        GetOrtEnv(), MODEL_PATH "engine/dummy-decoder", nullptr, R"({"model":{"type":"llama"}})");
    ep_sliding_cfg->engine.dynamic_batching.reset();
    ep_sliding_cfg->model.decoder.sliding_window = Config::Model::Decoder::SlidingWindow{};
    ep_sliding_cfg->model.decoder.sliding_window->window_size = 8;
    ep_sliding_cfg->model.decoder.sliding_window->slide_inputs = false;
    ep_sliding_cfg->model.decoder.sliding_window->slide_key_value_cache = true;
    ep_sliding_cfg->search.past_present_share_buffer = true;
    auto ep_sliding_model = CreateModel(GetOrtEnv(), std::move(ep_sliding_cfg));

    ProviderManagedSlidingDevice ep_device{*ep_sliding_model};
    auto ep_engine = std::make_shared<Engine>(ep_sliding_model);
    EXPECT_EQ(ep_engine->GetCapabilities().configured_max_batch_size, 4u);
    EXPECT_EQ(ep_engine->GetCapabilities().max_request_length, 0u);
    EXPECT_EQ(ep_device.CreateCount(), 0u);

    auto req_a = CreateEngineRequest(ep_engine, 32);
    auto req_b = CreateEngineRequest(ep_engine, 32);
    req_a->BeginTurn(std::array<int32_t, 3>{2, 3, 4}, std::optional<size_t>{1});
    req_b->BeginTurn(std::array<int32_t, 2>{5, 6}, std::optional<size_t>{1});

    StaticCacheManager static_cache{ep_sliding_model};
    std::vector<std::shared_ptr<Request>> batch{req_a, req_b};
    ASSERT_TRUE(static_cache.CanAllocate(batch));
    static_cache.Allocate(batch);
    EXPECT_EQ(ep_device.CreateCount(), 1u);
    ASSERT_NE(static_cache.Cache(), nullptr);
    ASSERT_FALSE(static_cache.Cache()->inputs_.empty());
    ASSERT_FALSE(static_cache.Cache()->outputs_.empty());
    EXPECT_EQ(static_cache.Cache()->inputs_[0], static_cache.Cache()->outputs_[0]);
    EXPECT_EQ(static_cache.Cache()->inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{2, 2, 8, 4}));
  }

  // Valid cache-only model: Engine advertises batch_size=1, admits one request at a time when two
  // requests are queued, and runs a 3-token prompt into 8 KV slots followed by 1-slot decode steps.
  auto cache_only_model = CreateModel(GetOrtEnv(), pkg.path.string().c_str());
  auto engine = std::make_shared<Engine>(cache_only_model);
  EXPECT_EQ(engine->GetCapabilities().configured_max_batch_size, 1u);
  EXPECT_EQ(engine->GetCapabilities().max_request_length, 16u);

  auto first = CreateEngineRequest(engine, 16);
  auto second = CreateEngineRequest(engine, 16);
  first->BeginTurn(std::array<int32_t, 3>{2, 3, 4}, std::optional<size_t>{2});
  second->BeginTurn(std::array<int32_t, 2>{5, 6}, std::optional<size_t>{2});

  std::vector<int32_t> first_tokens;
  std::vector<int32_t> second_tokens;
  while (engine->HasPendingRequests()) {
    const auto event = RunOne(*engine);
    ASSERT_NE(event.flags & EngineEventFlagToken, 0u);
    if (event.request == first) {
      first_tokens.push_back(event.token);
    } else if (event.request == second) {
      second_tokens.push_back(event.token);
    }
  }

  EXPECT_TRUE(first->IsTurnComplete());
  EXPECT_TRUE(second->IsTurnComplete());
  EXPECT_EQ(first_tokens, (std::vector<int32_t>{7, 7}));
  EXPECT_EQ(second_tokens, (std::vector<int32_t>{11, 7}));
}

TEST_F(EngineRunTest, RunDoesNotReturnNullWhenCapacityDefersPendingWork) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  engine.cache->SetCanAllocate(false);
  auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine.engine);
  request->BeginTurn(prompt, std::optional<size_t>{1});

  const auto deferred = RunOne(*engine.engine);
  EXPECT_EQ(deferred.flags, EngineEventFlagCapacityBlocked);
  EXPECT_EQ(deferred.error_code, EngineErrorCode::CapacityDeferred);

  EXPECT_TRUE(engine.engine->HasPendingRequests());
  EXPECT_EQ(request->status_, RequestStatus::Assigned);

  engine.cache->SetCanAllocate(true);
  EXPECT_EQ(RunOne(*engine.engine).request, request);
}

TEST_F(EngineRunTest, CancelAndCloseAtCapacityPreservesPeer) {
  const int32_t filler = EosToken(*model_) == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, filler);
  auto canceled = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto peer = CreateRequestWithPrompt(engine.engine, Prompt(20));
  auto replacement = CreateRequestWithPrompt(engine.engine, Prompt(30));

  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);
  ASSERT_TRUE(engine.cache->IsResident(canceled));
  ASSERT_TRUE(engine.cache->IsResident(peer));
  EXPECT_FALSE(engine.cache->IsResident(replacement));

  ASSERT_TRUE(canceled->Cancel(canceled->CurrentTurnId()));
  const auto terminal = RunOne(*engine.engine);
  EXPECT_EQ(terminal.request, canceled);
  EXPECT_EQ(terminal.flags, EngineEventFlagTurnFinished);
  EXPECT_EQ(terminal.finish_reason, GenerationFinishReason::Canceled);
  EXPECT_TRUE(engine.cache->IsResident(canceled));
  EXPECT_EQ(RunOne(*engine.engine).request, peer);
  EXPECT_FALSE(engine.cache->IsResident(replacement));
  const auto peer_length = peer->ProcessedSequenceLength();

  canceled->Close();
  EXPECT_FALSE(engine.cache->IsResident(canceled));
  ASSERT_EQ(engine.engine->Run(events), 2u);
  EXPECT_TRUE(engine.cache->IsResident(replacement));
  EXPECT_TRUE(engine.cache->IsResident(peer));
  EXPECT_EQ(peer->ProcessedSequenceLength(), peer_length + 1);
  EXPECT_EQ(engine.cache->AllocatedCount(), 2u);
}

TEST_F(EngineRunTest, RetryableExecutionFailureRollsBackAndCanRetry) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto prompt = Prompt(10);
  auto request = CreateEngineRequest(engine.engine);
  request->BeginTurn(prompt, std::optional<size_t>{1});
  const auto before = request->Snapshot();
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableDuringExecution);

  const auto retryable = RunOne(*engine.engine);
  EXPECT_EQ(retryable.flags, EngineEventFlagRetryable);
  EXPECT_EQ(retryable.error_code, EngineErrorCode::RetryableExecution);

  const auto rolled_back = request->Snapshot();
  EXPECT_EQ(rolled_back.status, before.status);
  EXPECT_EQ(rolled_back.current_sequence_length, before.current_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  auto ready = RunOne(*engine.engine);
  EXPECT_EQ(ready.request, request);
  EXPECT_TRUE(request->IsTurnComplete());
  EXPECT_EQ(ready.token, 5);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
}

TEST_F(EngineRunTest, ContinuedResidentRollsBackToQueuedAndCanRetry) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);

  const std::vector<int32_t> continuation{5, 6};
  request->BeginTurn(continuation);
  const auto before = request->Snapshot();
  ASSERT_EQ(before.status, RequestStatus::Assigned);
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableDuringExecution);

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  const auto rolled_back = request->Snapshot();
  EXPECT_EQ(rolled_back.status, RequestStatus::Assigned);
  EXPECT_EQ(rolled_back.current_sequence_length, before.current_sequence_length);
  EXPECT_EQ(rolled_back.processed_sequence_length,
            before.processed_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);

  auto ready = RunOne(*engine.engine);
  EXPECT_EQ(ready.request, request);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
}

TEST_F(EngineRunTest, PartialPrefillCommitsOneTransactionAndReturnsNoEvents) {
  model_ = LoadDummyDecoderModelWithChunking(/*chunk_size=*/2);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);

  std::array<EngineEvent, 1> storage;
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_EQ(engine.executor->decode_calls, 1);
  EXPECT_EQ(request->ProcessedSequenceLength(), 2);
  EXPECT_TRUE(request->IsPrefill());
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, request);
  EXPECT_EQ(engine.executor->decode_calls, 2);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  const size_t calls_before = engine.executor->decoded_token_counts.size();
  const std::vector<int32_t> continuation{5, 6, 7, 8, 9};
  request->BeginTurn(continuation);
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_TRUE(engine.engine->HasPendingRequests());
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_TRUE(engine.engine->HasPendingRequests());
  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, request);

  ASSERT_EQ(engine.executor->decoded_token_counts.size(), calls_before + 3);
  EXPECT_EQ(engine.executor->decoded_token_counts[calls_before], 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[calls_before + 1], 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[calls_before + 2], 1u);
  EXPECT_EQ(request->ProcessedSequenceLength(),
            request->CurrentSequenceLength());
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
}

TEST_F(EngineRunTest, UnserviceableContinuationPublishesTerminalFailure) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  const std::vector<int32_t> continuation{5, 6};
  request->BeginTurn(continuation);
  engine.cache->SetUnserviceableRequest(request);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::RequestUnserviceable);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->FinishReason(), GenerationFinishReason::Failed);
  EXPECT_NO_THROW(request->Close());
  EXPECT_EQ(request->status_, RequestStatus::Closed);
}

TEST_F(EngineRunTest, ExecutionCapacityFailureRollsBackWithoutPoisoningEngine) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  const auto before = request->Snapshot();
  engine.executor->SetNextFailure(ScriptedExecutionFailure::CapacityExceeded);

  const auto capacity = RunOne(*engine.engine);
  EXPECT_EQ(capacity.flags, EngineEventFlagCapacityBlocked);
  EXPECT_EQ(capacity.error_code,
            EngineErrorCode::ExecutionCapacityExceeded);

  const auto rolled_back = request->Snapshot();
  EXPECT_EQ(rolled_back.status, before.status);
  EXPECT_EQ(rolled_back.current_sequence_length,
            before.current_sequence_length);
  EXPECT_EQ(rolled_back.processed_sequence_length,
            before.processed_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  auto ready = RunOne(*engine.engine);
  EXPECT_EQ(ready.request, request);
  EXPECT_TRUE(request->IsTurnComplete());
}

TEST_F(EngineRunTest, PostProcessingFailureRestoresSearchAndCanRetry) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  const auto before = request->Snapshot();
  engine.executor->SetNextFailure(ScriptedExecutionFailure::PostProcessing);

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  const auto rolled_back = request->Snapshot();
  EXPECT_EQ(rolled_back.status, before.status);
  EXPECT_EQ(rolled_back.current_sequence_length, before.current_sequence_length);
  EXPECT_EQ(rolled_back.processed_sequence_length,
            before.processed_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);

  auto ready = RunOne(*engine.engine);
  EXPECT_EQ(ready.request, request);
  EXPECT_TRUE(request->IsTurnComplete());
}

TEST_F(EngineRunTest, LaterRequestFailureRestoresEarlierSample) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto control = std::make_shared<RequestPostProcessingControl>();
  // Only the second Request's own post-processing fails: the shared scoring device hands every
  // Request the same failing Search, and the control selects which one actually throws.
  FailingPostProcessingDevice device{*model_->p_device_scoring_, control};
  ScopedScoringDevice scoped_device{*model_, device};
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  control->target_search_index = 1;
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);
  const auto first_before = first->Snapshot();
  const auto second_before = second->Snapshot();

  control->fail = true;

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  EXPECT_EQ(first->Snapshot().current_sequence_length,
            first_before.current_sequence_length);
  EXPECT_EQ(second->Snapshot().current_sequence_length,
            second_before.current_sequence_length);
  EXPECT_EQ(first->status_, RequestStatus::Assigned);
  EXPECT_EQ(second->status_, RequestStatus::Assigned);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);

  control->fail = false;
  auto ready = RunOne(*engine.engine);
  EXPECT_EQ(ready.request, first);
  EXPECT_EQ(first->CurrentSequenceLength(),
            first_before.current_sequence_length + 1);
  EXPECT_EQ(second->CurrentSequenceLength(),
            second_before.current_sequence_length + 1);
}

TEST_F(EngineRunTest, ClosingUndrainedReadyRequestPurgesItFromQueue) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  second->Close();
  ASSERT_EQ(second->status_, RequestStatus::Closed);

  EXPECT_EQ(RunOne(*engine.engine).request, first);
}

TEST_F(EngineRunTest, ClosingOnlyDrainedReadyRequestClearsQueue) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);

  ASSERT_EQ(RunOne(*engine.engine).request, request);
  request->Close();

  EXPECT_EQ(request->status_, RequestStatus::Closed);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagNone);
}

TEST_F(EngineRunTest, StaticTurnCompleteRowIsNotRepublishedWhilePeerRuns) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/4, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{cache, std::move(scheduler),
                                  std::move(executor)};
  auto engine = std::make_shared<Engine>(model_, std::move(dependencies));

  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  RequestOptions first_options;
  first_options.max_session_tokens = first_prompt.size() + 1;
  RequestOptions second_options;
  second_options.max_session_tokens = second_prompt.size() + 3;
  auto first = engine->CreateRequest(first_options);
  first->BeginTurn(first_prompt);
  auto second = engine->CreateRequest(second_options);
  second->BeginTurn(second_prompt);

  ASSERT_EQ(RunOne(*engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(RunOne(*engine).request, second);  // Drain the other event from the same model run.
  ASSERT_EQ(executor_observer->decode_calls, 1);

  EXPECT_EQ(RunOne(*engine).request, second);
  EXPECT_EQ(executor_observer->decode_calls, 2);
}

TEST_F(EngineRunTest, FatalExecutionFailureMarksEngineUnhealthy) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto prompt = Prompt(10);
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetNextFailure(ScriptedExecutionFailure::Fatal);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.turn_id, request->CurrentTurnId());
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.finish_reason, GenerationFinishReason::Failed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineExecutionFailure);
  EXPECT_THROW(
      static_cast<void>(engine.engine->Run({})), EngineStepError);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);

  EXPECT_EQ(engine.executor->decode_calls, 1);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  request->Close();
  EXPECT_EQ(request->status_, RequestStatus::Closed);
}

TEST_F(EngineRunTest, FatalDiagnosticCaptureFailureDrainsExecutionFallback) {
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/1);
  auto scheduler = Scheduler::Create(model_, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, /*forced_token=*/5);
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{
      cache,
      std::move(scheduler),
      std::move(executor)};
  dependencies.make_step_error = CaptureBadAllocInsteadOfStepError;
  auto engine = std::make_shared<Engine>(
      model_, std::move(dependencies));
  auto request = CreateRequestWithPrompt(
      engine, Prompt(10));
  executor_observer->SetNextFailure(ScriptedExecutionFailure::Fatal);

  const auto failure = RunOne(*engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(
      failure.flags,
      EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(
      failure.error_code,
      EngineErrorCode::EngineExecutionFailure);

  try {
    static_cast<void>(RunOne(*engine));
    FAIL() << "Expected the retained fatal fallback.";
  } catch (const EngineStepError& error) {
    EXPECT_EQ(
        error.Outcome().kind,
        StepOutcomeKind::FatalExecutionFailure);
    EXPECT_STREQ(
        error.what(),
        "The Engine encountered a fatal failure, and the underlying exception could not be recorded.");
  }
}

TEST_F(EngineRunTest, FatalExecutionFailurePublishesEveryAffectedTurn) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto first = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(
      engine.engine, Prompt(20));
  engine.executor->SetNextFailure(ScriptedExecutionFailure::Fatal);

  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine.engine->Run(events), events.size());
  EXPECT_EQ(events[0].request, first);
  EXPECT_EQ(events[1].request, second);
  for (const auto& event : events) {
    ASSERT_NE(event.request, nullptr);
    EXPECT_EQ(event.turn_id, event.request->CurrentTurnId());
    EXPECT_EQ(event.flags,
              EngineEventFlagTurnFinished | EngineEventFlagFailed);
    EXPECT_EQ(event.finish_reason, GenerationFinishReason::Failed);
    EXPECT_EQ(event.error_code, EngineErrorCode::EngineExecutionFailure);
    EXPECT_EQ(event.usage.prompt_tokens, event.request->TurnPromptTokens());
    EXPECT_EQ(event.usage.generated_tokens,
              event.request->TurnGeneratedTokens());
  }
  EXPECT_EQ(first->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(second->status_, RequestStatus::TurnComplete);
  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, FatalFailurePublishesQueuedTurnsAfterEventCapacitySwap) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, /*forced_token=*/5);
  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t seed : {10, 20, 30}) {
    auto request = CreateEngineRequest(engine.engine);
    request->BeginTurn(Prompt(seed), std::optional<size_t>{2});
    requests.push_back(std::move(request));
  }

  const auto first_token = RunOne(*engine.engine);
  ASSERT_EQ(first_token.request, requests[0]);
  ASSERT_EQ(first_token.flags, EngineEventFlagToken);
  ASSERT_EQ(requests[0]->status_, RequestStatus::Active);
  ASSERT_EQ(requests[1]->status_, RequestStatus::Assigned);
  ASSERT_EQ(requests[2]->status_, RequestStatus::Assigned);

  engine.executor->SetNextFailure(ScriptedExecutionFailure::Fatal);
  std::array<EngineEvent, 3> failures;
  ASSERT_EQ(engine.engine->Run(failures), failures.size());
  for (size_t i = 0; i < failures.size(); ++i) {
    EXPECT_EQ(failures[i].request, requests[i]);
    EXPECT_EQ(
        failures[i].flags,
        EngineEventFlagTurnFinished | EngineEventFlagFailed);
    EXPECT_EQ(
        failures[i].error_code,
        EngineErrorCode::EngineExecutionFailure);
    EXPECT_EQ(requests[i]->status_, RequestStatus::TurnComplete);
  }
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, FatalFailureFinishesLastPendingSpeculativeToken) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/2, filler);
  // Seven drafts: the verify step publishes them and its bonus token, then the two queued requests fail.
  constexpr size_t kDrafts = 7;
  engine.cache->SetMaxDraftTokensPerStep(kDrafts);
  auto abandoned = CreateEngineRequest(engine.engine);
  auto survivor = CreateEngineRequest(engine.engine);
  ExternalRequestReference abandoned_external{*abandoned};
  abandoned->BeginTurn(Prompt(10), std::optional<size_t>{1});
  survivor->BeginTurn(Prompt(20), std::optional<size_t>{16});

  std::array<EngineEvent, 2> prefill_events;
  ASSERT_EQ(engine.engine->Run(prefill_events), prefill_events.size());
  ASSERT_EQ(abandoned->status_, RequestStatus::TurnComplete);
  ASSERT_EQ(survivor->status_, RequestStatus::Active);
  survivor->SetDraftTokens(
      std::vector<int32_t>{11, 12, 13, 14, 15, 16, 17});
  engine.executor->SetVerifyRowTokens(
      std::vector<int32_t>{11, 12, 13, 14, 15, 16, 17, 25});

  const auto first_speculative_token = RunOne(*engine.engine);
  ASSERT_EQ(first_speculative_token.request, survivor);
  ASSERT_EQ(first_speculative_token.token, 11);
  auto queued_first = CreateRequestWithPrompt(
      engine.engine, Prompt(30));
  auto queued_second = CreateRequestWithPrompt(
      engine.engine, Prompt(40));
  abandoned_external.Release();
  engine.cache->ThrowDeallocateInvariantFailureOnce();
  EXPECT_TRUE(engine.engine->HasPendingRequests());

  constexpr std::array<int32_t, 7> expected_tokens{12, 13, 14, 15, 16, 17, 25};
  std::array<EngineEvent, expected_tokens.size() + 2> events;
  ASSERT_EQ(engine.engine->Run(events), events.size());
  for (size_t i = 0; i < expected_tokens.size(); ++i) {
    EXPECT_EQ(events[i].request, survivor);
    EXPECT_EQ(events[i].token, expected_tokens[i]);
    if (i + 1 == expected_tokens.size()) {
      EXPECT_EQ(
          events[i].flags,
          EngineEventFlagToken | EngineEventFlagTurnFinished |
              EngineEventFlagFailed);
      EXPECT_EQ(
          events[i].error_code,
          EngineErrorCode::EngineContractFailure);
    } else {
      EXPECT_EQ(events[i].flags, EngineEventFlagToken);
    }
  }
  for (size_t i = expected_tokens.size(); i < events.size(); ++i) {
    EXPECT_EQ(
        events[i].request,
        i == expected_tokens.size() ? queued_first : queued_second);
    EXPECT_EQ(
        events[i].flags,
        EngineEventFlagTurnFinished | EngineEventFlagFailed);
    EXPECT_EQ(
        events[i].error_code,
        EngineErrorCode::EngineContractFailure);
  }
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, StaticSchedulerFailureMarksEngineUnhealthy) {
  model_->config_->engine.dynamic_batching.reset();
  auto cache = std::make_shared<RecordingCacheManager>(
      model_, /*capacity=*/8, nullptr, /*supports_dynamic_batching=*/false);
  auto scheduler = std::make_unique<ThrowingStaticScheduler>(model_);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model_, cache, EosToken(*model_));
  auto* executor_observer = executor.get();
  EngineDependencies dependencies{
      cache, std::move(scheduler), std::move(executor)};
  auto engine = std::make_shared<Engine>(
      model_, std::move(dependencies));

  auto request = CreateRequestWithPrompt(engine, Prompt(10));

  const auto failure = RunOne(*engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.turn_id, request->CurrentTurnId());
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.finish_reason, GenerationFinishReason::Failed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->FinishReason(), GenerationFinishReason::Failed);
  EXPECT_EQ(executor_observer->decode_calls, 0);
  EXPECT_EQ(cache->AllocatedCount(), 0u);

  EXPECT_THROW(static_cast<void>(engine->Run({})), EngineStepError);
  EXPECT_THROW(static_cast<void>(RunOne(*engine)), EngineStepError);
}

TEST_F(EngineRunTest, FatalWithoutExecutableTurnAppendsRequestlessFailure) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);
  ExternalRequestReference external{*request};
  request->BeginTurn(Prompt(10));

  std::array<EngineEvent, 0> no_output;
  ASSERT_EQ(engine.engine->Run(no_output), 0u);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::TurnComplete);

  request->BeginTurn(std::array<int32_t, 1>{5});
  EXPECT_TRUE(request->Cancel(request->CurrentTurnId()));
  external.Release();
  engine.cache->ThrowDeallocateInvariantFailureOnce();

  EXPECT_TRUE(engine.engine->HasPendingRequests());
  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine.engine->Run(events), 1u);
  EXPECT_EQ(events[0].request, nullptr);
  EXPECT_EQ(events[0].flags, EngineEventFlagFailed);
  EXPECT_EQ(
      events[0].error_code,
      EngineErrorCode::EngineContractFailure);
}

TEST_F(EngineRunTest, BeginTurnIsRejectedAfterEngineBecomesUnhealthy) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto first_prompt = Prompt(10);
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_EQ(first->status_, RequestStatus::TurnComplete);

  auto second_prompt = Prompt(20);
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);
  engine.executor->SetNextFailure(ScriptedExecutionFailure::Fatal);
  EXPECT_EQ(
      RunOne(*engine.engine).flags,
      EngineEventFlagTurnFinished | EngineEventFlagFailed);

  const auto before = first->Snapshot();
  const std::vector<int32_t> continuation{5, 6};
  EXPECT_THROW(first->BeginTurn(continuation), EngineStepError);
  const auto after = first->Snapshot();
  EXPECT_EQ(after.status, RequestStatus::TurnComplete);
  EXPECT_EQ(after.current_sequence_length, before.current_sequence_length);
}

TEST_F(EngineRunTest, UnserviceableRequestDoesNotBlockFittingRequest) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto large_prompt = Prompt(10);
  auto fitting_prompt = Prompt(20);
  auto too_large =
      CreateRequestWithPrompt(engine.engine, large_prompt);
  auto fitting =
      CreateRequestWithPrompt(engine.engine, fitting_prompt);
  engine.cache->SetUnserviceableRequest(too_large);

  const auto failed = RunOne(*engine.engine);
  EXPECT_EQ(failed.request, too_large);
  EXPECT_EQ(failed.error_code, EngineErrorCode::RequestUnserviceable);
  EXPECT_EQ(RunOne(*engine.engine).request, fitting);
}

TEST_F(EngineRunTest, StructurallyOversizedRequestIsRejectedBeforePrefixAdoption) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 4;
  batching.max_batch_size = 2;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};

  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  source->Close();

  std::vector<int32_t> oversized_prompt(25, 7);
  EXPECT_THROW(
      static_cast<void>(CreateRequestWithPrompt(engine.engine, oversized_prompt)),
      std::runtime_error);
  auto warm = CreateRequestWithPrompt(engine.engine, prompt);

  EXPECT_EQ(warm->ProcessedSequenceLength(), 0);
  EXPECT_EQ(warm->AdoptedPrefixLength(), 0u);

  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 4u);
}

TEST_F(EngineRunTest, LaterFailurePreservesEarlierCommittedCycle) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/1, /*forced_token=*/5);
  auto first_prompt = Prompt(10);
  auto second_prompt = Prompt(20);
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);

  EXPECT_EQ(RunOne(*engine.engine).request, first);
  const auto committed = first->Snapshot();
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableBeforeExecution);

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  const auto after_abort = first->Snapshot();
  EXPECT_EQ(after_abort.status, committed.status);
  EXPECT_EQ(after_abort.current_sequence_length,
            committed.current_sequence_length);
  EXPECT_EQ(after_abort.processed_sequence_length,
            committed.processed_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
}

TEST_F(EngineRunTest, MixedDecodeAndPrefillCommitPlanOwnedTokenCounts) {
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 3;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto first_prompt = Prompt(10);
  auto decode = CreateRequestWithPrompt(engine.engine, first_prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, decode);
  const auto decode_before_mixed = decode->Snapshot();

  const std::vector<int32_t> long_prompt{2, 3, 4, 5, 6};
  auto prefill =
      CreateRequestWithPrompt(engine.engine, long_prompt);

  EXPECT_EQ(RunOne(*engine.engine).request, decode);

  ASSERT_EQ(engine.executor->decoded_batch_sizes.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_batch_sizes[1], 2u);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[1], 3u);
  ASSERT_EQ(engine.executor->decoded_request_ids[1].size(), 2u);
  EXPECT_EQ(engine.executor->decoded_request_ids[1][0], decode.get());
  EXPECT_EQ(engine.executor->decoded_request_ids[1][1], prefill.get());
  EXPECT_EQ(decode->ProcessedSequenceLength(),
            decode_before_mixed.processed_sequence_length + 1);
  EXPECT_EQ(prefill->ProcessedSequenceLength(), 2);
  EXPECT_TRUE(prefill->IsPrefill());
}

TEST_F(EngineRunTest, MixedRunRollbackPreservesProgressAndCacheResidents) {
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 3;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto first_prompt = Prompt(10);
  auto decode = CreateRequestWithPrompt(engine.engine, first_prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, decode);

  const std::vector<int32_t> long_prompt{2, 3, 4, 5, 6};
  auto prefill =
      CreateRequestWithPrompt(engine.engine, long_prompt);
  const auto decode_before = decode->Snapshot();
  const auto prefill_before = prefill->Snapshot();
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableDuringExecution);

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  const auto decode_after = decode->Snapshot();
  const auto prefill_after = prefill->Snapshot();
  EXPECT_EQ(decode_after.current_sequence_length,
            decode_before.current_sequence_length);
  EXPECT_EQ(decode_after.processed_sequence_length,
            decode_before.processed_sequence_length);
  EXPECT_EQ(prefill_after.status, prefill_before.status);
  EXPECT_EQ(prefill_after.current_sequence_length,
            prefill_before.current_sequence_length);
  EXPECT_EQ(prefill_after.processed_sequence_length,
            prefill_before.processed_sequence_length);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);

  EXPECT_EQ(RunOne(*engine.engine).request, decode);
  EXPECT_EQ(prefill->ProcessedSequenceLength(), 2);
  EXPECT_EQ(engine.cache->AllocatedCount(), 2u);
}

TEST_F(EngineRunTest, SpeculativeTraceReadsAndRestoresProcessEnvironment) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  const auto has_trace = [&]() {
    auto engine = MakeDoublesEngine(model_, 8, filler);
    engine.cache->SetMaxDraftTokensPerStep(1);
    auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
    EXPECT_EQ(RunOne(*engine.engine).request, request);
    request->SetDraftTokens(std::vector<int32_t>{11});
    engine.executor->SetVerifyRowTokens({12, 13});
    ::testing::internal::CaptureStdout();
    std::array<EngineEvent, 2> events;
    EXPECT_NO_THROW(static_cast<void>(engine.engine->Run(events)));
    return ::testing::internal::GetCapturedStdout().find("SpeculativeTrace") != std::string::npos;
  };

  ScopedEnvironmentVariable initially_disabled{"ORT_GENAI_TRACE_SPECULATIVE", "0"};
  EXPECT_FALSE(has_trace());
  {
    ScopedEnvironmentVariable enabled{"ORT_GENAI_TRACE_SPECULATIVE", "1"};
    EXPECT_TRUE(has_trace());
    {
      ScopedEnvironmentVariable disabled{"ORT_GENAI_TRACE_SPECULATIVE", "0"};
      EXPECT_FALSE(has_trace());
    }
    EXPECT_TRUE(has_trace());
  }
  EXPECT_FALSE(has_trace());
}

TEST_F(EngineRunTest, SpeculativeTraceDownloadsSharedBuffersOnce) {
  const auto copy_counts = [](bool tracing) {
    CountingCudaDevice device;
    auto model = LoadDummyDecoderModel();
    model->p_device_inputs_ = &device;
    const int32_t eos = EosToken(*model);
    const int32_t filler = eos == 5 ? 6 : 5;
    auto engine = MakeDoublesEngine(model, 8, filler);
    engine.cache->SetMaxDraftTokensPerStep(3);
    auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
    auto second = CreateRequestWithPrompt(engine.engine, Prompt(10));
    std::array<EngineEvent, 2> prefill;
    EXPECT_EQ(engine.engine->Run(prefill), 2u);
    first->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
    second->SetDraftTokens(std::vector<int32_t>{15, 16, 17});
    engine.executor->SetVerifyRowTokens({11, 12, 13, 14, 15, 16, 17, 18});
    device.state->device_to_host_copies = 0;
    device.state->argmax_rows.clear();

    ScopedEnvironmentVariable trace_enabled{"ORT_GENAI_TRACE_SPECULATIVE", tracing ? "1" : "0"};
    ::testing::internal::CaptureStdout();
    std::array<EngineEvent, 8> events;
    EXPECT_EQ(engine.engine->Run(events), 8u);
    const auto output = ::testing::internal::GetCapturedStdout();
    EXPECT_EQ(output.find("SpeculativeTrace") != std::string::npos, tracing);
    return std::pair{device.state->device_to_host_copies, !device.state->argmax_rows.empty()};
  };

  const auto [without_trace, device_argmax] = copy_counts(false);
  const auto [with_trace, traced_device_argmax] = copy_counts(true);
  EXPECT_EQ(traced_device_argmax, device_argmax);
  EXPECT_EQ(with_trace, without_trace + static_cast<size_t>(device_argmax));
}

TEST_F(EngineRunTest, SpeculativeTraceOrdersNonFiniteScores) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, 8, filler);
  engine.cache->SetMaxDraftTokensPerStep(1);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const size_t vocab_size = static_cast<size_t>(model_->config_->model.vocab_size);
  ASSERT_GT(vocab_size, 11u);
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<float> scores(vocab_size, std::numeric_limits<float>::quiet_NaN());
  scores[2] = scores[4] = infinity;
  scores[1] = scores[3] = 3.0f;
  scores[6] = -5.0f;
  scores[7] = scores[8] = -infinity;
  std::vector<float> bonus(vocab_size, -infinity);
  bonus[filler] = 1.0f;
  request->SetDraftTokens(std::vector<int32_t>{11});
  engine.executor->SetVerifyRowLogits({scores, bonus});

  ScopedEnvironmentVariable trace_enabled{"ORT_GENAI_TRACE_SPECULATIVE", "1"};
  ::testing::internal::CaptureStdout();
  std::array<EngineEvent, 2> events;
  EXPECT_NO_THROW(static_cast<void>(engine.engine->Run(events)));
  const auto trace_output = ::testing::internal::GetCapturedStdout();
  EXPECT_NE(trace_output.find("SpeculativeTrace {\"event\":\"verify\""), std::string::npos);
  EXPECT_NE(trace_output.find("\"draft_logit\":null"), std::string::npos);
  EXPECT_NE(trace_output.find("\"target_logit\":null"), std::string::npos);
  EXPECT_NE(trace_output.find(
                "\"top\":[[2,null],[4,null],[1,3],[3,3],[6,-5],[7,null],[8,null],[0,null]]"),
            std::string::npos);
}

// Without a fast-forward catch-up row, prompts take spare tokens in arrival order: each reads one
// token per step until the prompts before it finish their prefill, so earlier prompts reach their
// first token sooner instead of every prompt finishing its prefill together at the end.
TEST_F(EngineRunTest, PromptsTakeSpareTokensInArrivalOrder) {
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 8;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/11);
  const auto long_prompt = SequentialPrompt(20);
  std::vector<std::shared_ptr<Request>> prompts;
  for (int i = 0; i < 3; ++i)
    prompts.push_back(CreateRequestWithPrompt(engine.engine, long_prompt));

  std::vector<std::vector<size_t>> reads;  // per step, in arrival order
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    std::vector<size_t> step(prompts.size());
    for (const auto& entry : context.plan->requests) {
      const auto row = std::find_if(prompts.begin(), prompts.end(),
                                    [&](const auto& r) { return r.get() == entry.request_id; });
      step[static_cast<size_t>(row - prompts.begin())] = entry.unprocessed_token_count;
    }
    reads.push_back(step);
  });
  std::array<EngineEvent, 16> storage;
  const auto any_prefill = [&] {
    return std::any_of(prompts.begin(), prompts.end(), [](const auto& r) { return r->IsPrefill(); });
  };
  for (int step = 0; step < 20 && any_prefill(); ++step)
    engine.engine->Run(storage);

  const std::vector<std::vector<size_t>> expected{
      {6, 1, 1}, {6, 1, 1}, {6, 1, 1}, {2, 5, 1}, {1, 6, 1}, {1, 6, 1}, {1, 1, 6}, {1, 1, 6}, {1, 1, 2}};
  EXPECT_EQ(reads, expected);
}

// Under a chunk cap too, the earlier prompt keeps the larger share until it is read.
TEST_F(EngineRunTest, CappedPromptsTakeSpareTokensInArrivalOrder) {
  model_->config_->search.chunk_size = 4;
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 6;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/11);
  const auto long_prompt = SequentialPrompt(20);
  auto first = CreateRequestWithPrompt(engine.engine, long_prompt);
  auto second = CreateRequestWithPrompt(engine.engine, long_prompt);

  std::vector<std::vector<size_t>> reads;  // {first, second} per step
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    std::vector<size_t> step(2);
    for (const auto& entry : context.plan->requests)
      step[entry.request_id == first.get() ? 0 : 1] = entry.unprocessed_token_count;
    reads.push_back(step);
  });
  for (int step = 0; step < 3; ++step)
    RunOne(*engine.engine);
  EXPECT_EQ(reads, (std::vector<std::vector<size_t>>{{4, 2}, {4, 2}, {4, 2}}));
}

// When capacity planning drops a draft, the token it would have used goes to the prefill.
TEST_F(EngineRunTest, DraftDroppedByCapacityPlanningGivesItsTokenToThePrefill) {
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 4;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/11);
  engine.cache->SetMaxDraftTokensPerStep(1);
  auto decode = CreateRequestWithPrompt(engine.engine, Prompt(10));
  RunOne(*engine.engine);
  decode->SetDraftTokens(std::array<int32_t, 1>{11});
  const auto long_prompt = SequentialPrompt(20);
  auto prefill = CreateRequestWithPrompt(engine.engine, long_prompt);

  engine.cache->DeferDraftedRequestsOnce();
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    EXPECT_EQ(context.plan->token_count, 4u);
    for (const auto& entry : context.plan->requests) {
      const bool is_prefill = entry.request_id == prefill.get();
      EXPECT_EQ(entry.unprocessed_token_count, is_prefill ? 3u : 1u);
      EXPECT_EQ(entry.draft_token_count, 0u);
    }
  });
  RunOne(*engine.engine);
}

// The requests that verify together can differ from the ones that drafted together, so the draft limits have to bound the
// batch the scheduler selects, not only the one that proposed.
TEST_F(EngineRunTest, DraftLimitsBoundTheBatchTheSchedulerSelects) {
  model_->config_->model.dflash2.max_verify_rows = 16;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  engine.cache->SetMaxDraftTokensPerStep(15);
  auto alone = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto deferred = CreateRequestWithPrompt(engine.engine, Prompt(20));
  std::array<EngineEvent, 32> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);

  // Drafts per request of each step, in {alone, deferred} order; -1 for a request that did not run.
  std::vector<std::array<int, 2>> drafts;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    std::array<int, 2> step{-1, -1};
    for (const auto& entry : context.plan->requests) {
      step[entry.request_id == alone.get() ? 0 : 1] = static_cast<int>(entry.draft_token_count);
      // What the cache reserved covers the drafts that run, not the ones proposed.
      EXPECT_EQ(entry.target_cache_slots,
                static_cast<size_t>(entry.request->ProcessedSequenceLength()) + 1 + entry.draft_token_count);
    }
    drafts.push_back(step);
  });
  const std::vector<int32_t> proposal(15, 11);
  const std::span<const int32_t> seven = std::span<const int32_t>{proposal}.first(7);

  // Two requests draft 7 tokens each. One of them is deferred, so the other one runs and then drafts 15 alone.
  alone->SetDraftTokens(seven);
  deferred->SetDraftTokens(seven);
  engine.cache->SetCapacityDeferredRequest(deferred);
  ASSERT_EQ(engine.engine->Run(events), 1u);
  ASSERT_EQ(deferred->PendingDraftTokenCount(), 7u);
  alone->SetDraftTokens(proposal);

  // Together they hold 24 rows for a limit of 16, so each verifies 7 of its drafts and emits them with a bonus token.
  engine.cache->SetCapacityDeferredRequest(nullptr);
  engine.executor->SetForcedToken(11);
  EXPECT_EQ(engine.engine->Run(events), 16u);
  EXPECT_EQ(drafts, (std::vector<std::array<int, 2>>{{7, -1}, {7, 7}}));
  EXPECT_EQ(engine.executor->decoded_token_counts.back(), 16u);
  EXPECT_EQ(alone->PendingDraftTokenCount(), 0u);
}

// Neither limit defers a request: past max_drafting_requests, or with more anchor rows than max_verify_rows, every
// decoding request still runs its anchor row, and the tokens its drafts would have taken go to a prompt.
TEST_F(EngineRunTest, DraftLimitsKeepEveryAnchorRowAndGiveTheirTokensToThePrompt) {
  struct Limits {
    int max_drafting_requests;
    int max_verify_rows;
  };
  for (const auto& limits : {Limits{2, 0}, Limits{0, 2}}) {
    SCOPED_TRACE(::testing::Message() << limits.max_drafting_requests << " / " << limits.max_verify_rows);
    auto model = LoadDummyDecoderModel();
    model->config_->engine.dynamic_batching = Config::Engine::DynamicBatching{};
    model->config_->engine.dynamic_batching->max_scheduled_tokens = 12;
    model->config_->model.dflash2.max_drafting_requests = limits.max_drafting_requests;
    model->config_->model.dflash2.max_verify_rows = limits.max_verify_rows;
    auto engine = MakeDoublesEngine(model, /*capacity=*/8, /*forced_token=*/5);
    engine.cache->SetMaxDraftTokensPerStep(3);
    std::vector<std::shared_ptr<Request>> decoding;
    for (const int32_t seed : {10, 20, 30}) decoding.push_back(CreateRequestWithPrompt(engine.engine, Prompt(seed)));
    std::array<EngineEvent, 16> events;
    ASSERT_EQ(engine.engine->Run(events), 3u);
    for (const auto& request : decoding) request->SetDraftTokens(std::array<int32_t, 3>{11, 12, 13});
    auto prompt = CreateRequestWithPrompt(engine.engine, SequentialPrompt(20));

    engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
      ASSERT_NE(context.plan, nullptr);
      ASSERT_EQ(context.plan->requests.size(), 4u);
      for (const auto& entry : context.plan->requests) {
        EXPECT_EQ(entry.draft_token_count, 0u);
        EXPECT_EQ(entry.unprocessed_token_count, entry.request_id == prompt.get() ? 9u : 1u);
      }
    });
    EXPECT_EQ(engine.engine->Run(events), 3u);
  }
}

// A tree cut by the limits keeps its first, shallowest nodes, whose parents are all kept. A child that was cut can still
// be the next token: it comes from its parent's row instead.
TEST_F(EngineRunTest, DraftLimitsCutATreeToItsShallowestNodes) {
  model_->config_->model.dflash2.max_verify_rows = 8;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  engine.cache->SetMaxDraftTokensPerStep(5);
  auto tree = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto peer = CreateRequestWithPrompt(engine.engine, Prompt(20));
  std::array<EngineEvent, 8> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);

  // Nodes 1-3 are the root's children 11, 15 and 12; nodes 4 and 5 (token 14, below node 3) do not fit in 8 / 2 rows.
  tree->SetDraftTree(std::array<int32_t, 5>{11, 15, 12, 13, 14}, std::array<int32_t, 6>{-1, 0, 0, 0, 1, 3},
                     std::array<int32_t, 6>{0, 1, 1, 1, 2, 2});
  engine.executor->SetVerifyRowTokens({12, 30, 30, 14, 7});  // the tree's root and three nodes, then the peer
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 14);
  EXPECT_EQ(events[2].request, peer);
  EXPECT_EQ(events[2].token, 7);
  ASSERT_EQ(engine.cache->tree_commits.size(), 1u);
  EXPECT_EQ(engine.cache->tree_commits[0].step_tokens, 4u);
  EXPECT_EQ(engine.cache->tree_commits[0].accepted_nodes, (std::vector<int32_t>{0, 3}));
}

TEST_F(EngineRunTest, SpeculativeRunKeepsAcceptedPrefixAndEmitsAllTokens) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->status_, RequestStatus::Active);
  const int64_t length_after_prefill = request->CurrentSequenceLength();
  const size_t generated_after_prefill = request->TurnGeneratedTokens();

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 21, 22});

  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);

  EXPECT_EQ(events[0].request, request);
  EXPECT_EQ(events[0].flags, EngineEventFlagToken);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].request, request);
  EXPECT_EQ(events[1].flags, EngineEventFlagToken);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].request, request);
  EXPECT_EQ(events[2].flags, EngineEventFlagToken);
  EXPECT_EQ(events[2].token, 21);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[1], 4u);
  ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
  EXPECT_EQ(engine.cache->prefix_commits[0].row, 0u);
  EXPECT_EQ(engine.cache->prefix_commits[0].request_id, request.get());
  EXPECT_EQ(engine.cache->prefix_commits[0].step_tokens, 4u);
  EXPECT_EQ(engine.cache->prefix_commits[0].kept_tokens, 3u);
  EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 3);
  EXPECT_EQ(request->ProcessedSequenceLength(), length_after_prefill + 2);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 3);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
}

// A draft proposal belongs to the turn it was proposed under: the drafter produced it knowing that
// turn's guidance, minimum, repetition penalty, and n-gram blocking. Every terminal boundary must
// take the proposal with it, or a later turn -- whose different policy never validated those
// drafts, and which may forbid drafting entirely -- would verify them anyway.
TEST_F(EngineRunTest, FailedTurnDiscardsPendingDraftsAndTheNextTurnPolicyGoverns) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto failing = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, failing);
  ASSERT_EQ(failing->status_, RequestStatus::Active);
  failing->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  ASSERT_EQ(failing->PendingDraftTokenCount(), 3u);

  // A recoverable per-request failure: the scheduler reports this Request unserviceable, its turn
  // is failed, and the Engine itself stays healthy.
  engine.cache->SetUnserviceableRequest(failing);
  const auto failure = RunOne(*engine.engine);
  ASSERT_EQ(failure.request, failing);
  ASSERT_EQ(failure.error_code, EngineErrorCode::RequestUnserviceable);
  ASSERT_EQ(failing->FinishReason(), GenerationFinishReason::Failed);
  ASSERT_EQ(failing->status_, RequestStatus::TurnComplete);

  // The proposal died with the turn instead of waiting for whatever runs next.
  EXPECT_EQ(failing->PendingDraftTokenCount(), 0u);
  // The failed turn also released this Request's model state, so it cannot continue at all, and it
  // no longer accepts a proposal either.
  EXPECT_THROW(failing->SetDraftTokens(std::vector<int32_t>{11, 12, 13}),
               std::runtime_error);
  EXPECT_THROW(failing->BeginTurn(std::vector<int32_t>{7}), std::runtime_error);
  engine.cache->SetUnserviceableRequest({});

  // The other half of the boundary, on the same healthy Engine: a Request that ends a drafted turn
  // starts its next turn with no proposal and under that turn's own policy.
  auto reused = CreateEngineRequest(engine.engine);
  TurnOptions drafted_turn;
  drafted_turn.request = reused;
  drafted_turn.max_generated_tokens = 2;
  reused->BeginTurn(Prompt(20), drafted_turn);
  ASSERT_EQ(RunOne(*engine.engine).request, reused);
  ASSERT_EQ(reused->status_, RequestStatus::Active);
  reused->SetDraftTokens(std::vector<int32_t>{21, 22, 23});
  engine.executor->SetVerifyRowTokens({21, 22, 23, 24});
  while (!reused->IsTurnComplete()) {
    static_cast<void>(RunOne(*engine.engine));
  }
  EXPECT_EQ(reused->PendingDraftTokenCount(), 0u);

  // The next turn masks end-of-stream until it has generated three tokens. Old proposals must
  // still be discarded even though the new turn can verify fresh drafts with its own EOS floor.
  engine.executor->SetVerifyRowTokens({});
  engine.executor->SetForcedToken(eos);
  const size_t prefix_commits_before = engine.cache->prefix_commits.size();
  TurnOptions floored_turn;
  floored_turn.request = reused;
  floored_turn.min_generated_tokens = 3;
  floored_turn.max_generated_tokens = 3;
  reused->BeginTurn(std::vector<int32_t>{7}, floored_turn);
  EXPECT_EQ(reused->PendingDraftTokenCount(), 0u);
  EXPECT_EQ(reused->DraftTokenValidationError(), nullptr);
  EXPECT_THROW(reused->SetDraftTokens(std::vector<int32_t>{21, 22, 23}),
               std::runtime_error);

  std::vector<int32_t> generated;
  std::array<EngineEvent, 8> storage;
  for (int step = 0; step < 32 && !reused->IsTurnComplete(); ++step) {
    const size_t count = engine.engine->Run(storage);
    for (size_t i = 0; i < count; ++i) {
      if (storage[i].flags & EngineEventFlagToken) {
        generated.push_back(storage[i].token);
      }
    }
  }

  // The floor held for every one of this turn's tokens, and no step verified a draft: a proposal
  // carried across the boundary would have produced verification rows and a partial prefix commit.
  ASSERT_TRUE(reused->IsTurnComplete());
  EXPECT_EQ(generated.size(), 3u);
  for (const int32_t token : generated) {
    EXPECT_NE(token, eos);
  }
  EXPECT_EQ(reused->FinishReason(), GenerationFinishReason::TurnLimit);
  EXPECT_EQ(engine.cache->prefix_commits.size(), prefix_commits_before);
}

TEST_F(EngineRunTest, SpeculativeMinimumMasksEosPerVerificationRow) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 11 ? 12 : 11;
  for (const bool sampled : {false, true}) {
    for (const bool bonus_below_floor : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "sampled=" << sampled
                                        << ", bonus_below_floor=" << bonus_below_floor);
      auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
      engine.cache->SetMaxDraftTokensPerStep(3);
      TurnOptions options;
      options.do_sample = sampled;
      if (sampled) {
        options.top_k = 2;
        options.top_p = 0.0f;
        options.seed = 13;
      }
      options.min_generated_tokens = bonus_below_floor ? 4 : 3;
      options.max_generated_tokens = 8;
      auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
      ASSERT_EQ(RunOne(*engine.engine).token, filler);
      ASSERT_EQ(request->DraftTokenValidationError(), nullptr);

      std::vector<int32_t> drafts{filler, filler};
      if (!bonus_below_floor) {
        drafts.push_back(eos);
      }
      request->SetDraftTokens(drafts);
      std::vector<float> row(model_->config_->model.vocab_size, -1000.0f);
      row[eos] = 1000.0f;
      row[filler] = 100.0f;
      engine.executor->SetVerifyRowLogits(
          std::vector<std::vector<float>>(drafts.size() + 1, row));
      std::array<EngineEvent, 8> events;
      const size_t count = engine.engine->Run(events);
      EXPECT_EQ(count, bonus_below_floor ? 3u : 2u);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_TRUE(events[i].flags & EngineEventFlagToken);
        EXPECT_EQ(events[i].token, filler);
      }
      EXPECT_EQ(request->TurnGeneratedTokens(), options.min_generated_tokens);
      EXPECT_EQ(request->IsTurnComplete(), !bonus_below_floor);
      if (!bonus_below_floor) {
        EXPECT_EQ(request->FinishReason(), GenerationFinishReason::EosToken);
      }
      ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
      EXPECT_TRUE(ValidateRequestInvariants(request->Snapshot()).empty());

      if (bonus_below_floor) {
        engine.executor->SetVerifyRowLogits({});
        engine.executor->SetForcedToken(eos);
        const auto terminal = RunOne(*engine.engine);
        EXPECT_TRUE(terminal.flags & EngineEventFlagTurnFinished);
        EXPECT_EQ(request->FinishReason(), GenerationFinishReason::EosToken);
        EXPECT_EQ(request->TurnGeneratedTokens(), 4u);
      }
    }
  }
}

TEST_F(EngineRunTest, SpeculativeMinimumPersistsCpuMasksForDeviceBackedRows) {
  CountingCudaDevice inputs(DeviceType::WEBGPU);
  inputs.state->separate_host_mirror = true;
  struct RestoreInputDevice {
    Model& model;
    DeviceInterface* original;
    ~RestoreInputDevice() { model.p_device_inputs_ = original; }
  } restore{*model_, model_->p_device_inputs_};
  model_->p_device_inputs_ = &inputs;
  ASSERT_EQ(model_->p_device_scoring_->GetType(), DeviceType::CPU);
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 11 ? 12 : 11;
  for (const bool sampled : {false, true}) {
    for (const bool bonus_below_floor : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "sampled=" << sampled
                                        << ", bonus_below_floor=" << bonus_below_floor);
      auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
      engine.cache->SetMaxDraftTokensPerStep(3);
      TurnOptions options;
      options.do_sample = sampled;
      options.top_k = sampled ? 2 : 1;
      options.top_p = 0.0f;
      options.seed = 13;
      options.min_generated_tokens = bonus_below_floor ? 4 : 3;
      options.max_generated_tokens = 8;
      auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
      ASSERT_EQ(RunOne(*engine.engine).token, filler);
      std::vector<int32_t> drafts{filler, filler};
      if (!bonus_below_floor) drafts.push_back(eos);
      request->SetDraftTokens(drafts);
      std::vector<float> row(model_->config_->model.vocab_size, -1000.0f);
      row[eos] = 1000.0f;
      row[filler] = 100.0f;
      engine.executor->SetVerifyRowLogits(
          std::vector<std::vector<float>>(drafts.size() + 1, row));
      const auto uploads_before = inputs.state->host_to_device_copies;
      std::array<EngineEvent, 8> events;
      const size_t count = engine.engine->Run(events);
      ASSERT_EQ(count, bonus_below_floor ? 3u : 2u);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_TRUE(events[i].flags & EngineEventFlagToken);
        EXPECT_EQ(events[i].token, filler);
      }
      EXPECT_EQ(request->TurnGeneratedTokens(), options.min_generated_tokens);
      EXPECT_EQ(request->IsTurnComplete(), !bonus_below_floor);
      // One upload creates the scripted logits; every masked verification row needs another.
      EXPECT_GE(inputs.state->host_to_device_copies - uploads_before,
                bonus_below_floor ? 4u : 3u);
      EXPECT_TRUE(ValidateRequestInvariants(request->Snapshot()).empty());
      if (bonus_below_floor) {
        engine.executor->SetVerifyRowLogits({});
        engine.executor->SetForcedToken(eos);
        EXPECT_TRUE(RunOne(*engine.engine).flags & EngineEventFlagTurnFinished);
      }
      EXPECT_EQ(request->FinishReason(), GenerationFinishReason::EosToken);
      EXPECT_EQ(request->TurnGeneratedTokens(), options.min_generated_tokens);
    }
  }
}

TEST_F(EngineRunTest, SpeculativeArgmaxOnlyRunsForGreedyDrafts) {
  CountingCudaDevice inputs;
  struct RestoreInputDevice {
    Model& model;
    DeviceInterface* original;
    ~RestoreInputDevice() { model.p_device_inputs_ = original; }
  } restore{*model_, model_->p_device_inputs_};
  model_->p_device_inputs_ = &inputs;
  const int32_t eos = EosToken(*model_);
  for (int scenario = 0; scenario < 4; ++scenario) {
    SCOPED_TRACE(scenario);
    auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
    engine.cache->SetMaxDraftTokensPerStep(2);
    auto first_options = scenario == 2 ? TurnOptions{} : SampledTurnOptions();
    auto second_options = scenario == 0 ? SampledTurnOptions() : TurnOptions{};
    auto first = CreateRequestWithPrompt(engine.engine, Prompt(10), first_options);
    auto second = CreateRequestWithPrompt(engine.engine, Prompt(20), second_options);
    std::array<EngineEvent, 2> prefill;
    ASSERT_EQ(engine.engine->Run(prefill), 2u);
    first->SetDraftTokens(std::vector<int32_t>{11, 12});
    if (scenario != 3)
      second->SetDraftTokens(std::vector<int32_t>{14});
    engine.executor->SetVerifyRowTokens(
        scenario == 3 ? std::vector<int32_t>{11, 21, 22, 14}
                      : std::vector<int32_t>{11, 21, 22, 14, 25});
    const auto argmax_before = inputs.state->host_argmax_calls;
    std::array<EngineEvent, 4> events;
    ASSERT_EQ(engine.engine->Run(events), scenario == 3 ? 3u : 4u);
    EXPECT_EQ(inputs.state->host_argmax_calls - argmax_before,
              scenario == 1 || scenario == 2 ? 1u : 0u);
    EXPECT_EQ(events[0].request, first);
    EXPECT_EQ(events[0].token, 11);
    EXPECT_EQ(events[1].request, first);
    EXPECT_EQ(events[1].token, 21);
    EXPECT_EQ(events[2].request, second);
    EXPECT_EQ(events[2].token, 14);
    if (scenario != 3)
      EXPECT_EQ(events[3].token, 25);
  }
}

TEST_F(EngineRunTest, SampledSpeculativeRunKeepsAcceptedPrefixAndCorrection) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10), SampledTurnOptions());
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const int64_t length_after_prefill = request->CurrentSequenceLength();
  const size_t generated_after_prefill = request->TurnGeneratedTokens();

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 21, 22});

  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 21);
  for (const auto& event : events) {
    EXPECT_EQ(event.request, request);
    EXPECT_EQ(event.flags, EngineEventFlagToken);
  }
  EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 3);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 3);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
  EXPECT_EQ(engine.cache->prefix_commits[0].kept_tokens, 3u);
  const auto stats = engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_proposed, 3u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 3u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
}

TEST_F(EngineRunTest, SampledRatioSpeculativeRunAcceptsDraftsAndEmitsBonus) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto options = SampledTurnOptions();
  options.temperature = 1.0f;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const std::array distributions{
      SingletonDraftDistribution(11), SingletonDraftDistribution(12)};
  request->SetDraftTokenDistributions(distributions);
  engine.executor->SetVerifyRowTokens({11, 12, 25});

  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 25);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().draft_tokens_accepted, 2u);
}

TEST_F(EngineRunTest, SampledLatticeProposalFollowsItsDrawsAndIsRatioVerified) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto options = SampledTurnOptions();
  options.temperature = 1.0f;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  // Three steps; the last is cut by the width. Step 1's row 1 is the one a walk that drew 12
  // reads, and it points at 14 rather than row 0's 13.
  Dflash2Lattice lattice;
  lattice.top_k = 2;
  lattice.candidate_ids = {11, 12, 13, 14, 15, 16};
  lattice.scores = {-100.0f, 0.0f, -100.0f, 0.0f,
                    0.0f, -100.0f, -100.0f, 0.0f,
                    0.0f, -100.0f, 0.0f, -100.0f};
  EngineRunTestAccess::PublishLattice(*engine.engine, *request, std::move(lattice), 2);
  EXPECT_EQ(EngineRunTestAccess::StagedDrafts(*request), (std::vector<int32_t>{12, 14}));
  EXPECT_EQ(EngineRunTestAccess::DraftDistributionCount(*request), 2u);

  engine.executor->SetVerifyRowTokens({12, 14, 25});
  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 14);
  EXPECT_EQ(events[2].token, 25);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().draft_tokens_accepted, 2u);
}

TEST_F(EngineRunTest, SampledRatioSpeculativeRunUsesCanonicalTargetForCorrection) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(1);
  const uint64_t seed = SeedWithFirstHostDrawBetween(0.31f, 0.34f);
  auto options = SampledTurnOptions(seed);
  options.temperature = 1.0f;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const std::array distributions{SingletonDraftDistribution(12)};
  request->SetDraftTokenDistributions(distributions);
  const auto target_logits = ThreeWayTargetLogits(
      static_cast<size_t>(model_->config_->model.vocab_size));
  engine.executor->SetVerifyRowLogits({target_logits, target_logits});

  std::array<EngineEvent, 2> events;
  ASSERT_EQ(engine.engine->Run(events), 1u);
  EXPECT_NE(events[0].token, 12);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().draft_tokens_accepted, 0u);
}

TEST_F(EngineRunTest, SampledRatioSpeculativeRunRetriesDeterministicallyFromItsSeed) {
  constexpr uint64_t seed = 9876;
  const auto direct = RunSeededRatioProposal(model_, seed, /*retry_before_verify=*/false);
  const auto retried = RunSeededRatioProposal(model_, seed, /*retry_before_verify=*/true);
  EXPECT_EQ(retried, direct);
}

TEST_F(EngineRunTest, FailedDflashPublicationRestoresEarlierRequestDraftRng) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(1);
  TargetTokenSelection distribution;
  distribution.indices = {11, 12};
  distribution.probs = {0.5f, 0.5f};
  uint32_t seed = 0;
  for (; seed < 1000; ++seed) {
    std::seed_seq seed_sequence{seed, 0u, 0x44464c53u};
    std::mt19937 draft_rng{seed_sequence};
    const auto first_draw = SampleSparseToken(distribution.indices, distribution.probs, draft_rng);
    if (first_draw != SampleSparseToken(distribution.indices, distribution.probs, draft_rng))
      break;
  }
  ASSERT_LT(seed, 1000u);
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10), SampledTurnOptions(seed));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20), SampledTurnOptions(seed + 1));
  auto reference = CreateRequestWithPrompt(engine.engine, Prompt(30), SampledTurnOptions(seed));
  std::array<EngineEvent, 3> prefill_events;
  ASSERT_EQ(engine.engine->Run(prefill_events), 3u);

  const std::array valid_distribution{distribution};
  reference->SetDraftTokenDistributions(valid_distribution);
  const int32_t expected = EngineRunTestAccess::DraftToken(*reference);
  reference->SetDraftTokens({});
  reference->SetDraftTokenDistributions(valid_distribution);
  ASSERT_NE(EngineRunTestAccess::DraftToken(*reference), expected);

  TargetTokenSelection invalid_distribution;
  invalid_distribution.indices = {11};
  const std::array<Request*, 2> requests{first.get(), second.get()};
  std::vector<std::vector<TargetTokenSelection>> distributions{{distribution}, {invalid_distribution}};
  EXPECT_THROW(EngineRunTestAccess::PublishDraftResults(*engine.engine, requests, distributions),
               std::runtime_error);
  ASSERT_EQ(first->PendingDraftTokenCount(), 1u);
  first->SetDraftTokens({});
  distributions[1] = {distribution};
  EXPECT_NO_THROW(EngineRunTestAccess::PublishDraftResults(*engine.engine, requests, distributions));
  ASSERT_EQ(first->PendingDraftTokenCount(), 1u);
  EXPECT_EQ(EngineRunTestAccess::DraftToken(*first), expected);
}

TEST_F(EngineRunTest, SampledSpeculativeBatchHandlesMixedDraftLengths) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  std::vector<std::shared_ptr<Request>> requests;
  for (int32_t prompt_seed : {20, 30}) {
    requests.push_back(CreateRequestWithPrompt(
        engine.engine, Prompt(prompt_seed),
        SampledTurnOptions(static_cast<uint64_t>(1234 + prompt_seed))));
  }

  std::array<EngineEvent, 2> prefill_events;
  ASSERT_EQ(engine.engine->Run(prefill_events), 2u);
  requests[0]->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  requests[1]->SetDraftTokens(std::vector<int32_t>{14});
  engine.executor->SetVerifyRowTokens({11, 22, 23, 24, 14, 25});

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 4u);
  EXPECT_EQ(events[0].request, requests[0]);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].request, requests[0]);
  EXPECT_EQ(events[1].token, 22);
  EXPECT_EQ(events[2].request, requests[1]);
  EXPECT_EQ(events[2].token, 14);
  EXPECT_EQ(events[3].request, requests[1]);
  EXPECT_EQ(events[3].token, 25);
  for (const auto& event : events) {
    EXPECT_EQ(event.flags, EngineEventFlagToken);
  }
  const auto stats = engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 2u);
  EXPECT_EQ(stats.draft_tokens_proposed, 4u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 3u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
}

TEST_F(EngineRunTest, SampledSpeculativeRunRespectsTurnTokenLimit) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto request = CreateEngineRequest(engine.engine);
  auto turn_options = SampledTurnOptions();
  turn_options.max_generated_tokens = 3;
  request->BeginTurn(Prompt(10), turn_options);

  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_EQ(request->TurnGeneratedTokens(), 1u);
  const int64_t length_after_prefill = request->CurrentSequenceLength();

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 13, 25});

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[0].flags, EngineEventFlagToken);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[1].flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(events[1].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 2);
  EXPECT_EQ(request->TurnGeneratedTokens(), 3u);
}

// The bonus row predicting EOS ends the turn without appending it, so the step's only visible
// tokens are the accepted drafts.
TEST_F(EngineRunTest, SpeculativeRunWithEosBonusTokenEmitsOnlyAcceptedDrafts) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const int64_t length_after_prefill = request->CurrentSequenceLength();
  const size_t generated_after_prefill = request->TurnGeneratedTokens();

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 13, eos});

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);

  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 13);
  EXPECT_EQ(events[0].flags, EngineEventFlagToken);
  EXPECT_EQ(events[1].flags, EngineEventFlagToken);
  EXPECT_EQ(
      events[2].flags,
      EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(events[2].finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 3);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 3);
}

TEST_F(EngineRunTest, SpeculativeRunAcceptingEveryDraftEmitsBonusToken) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const int64_t length_after_prefill = request->CurrentSequenceLength();
  const size_t generated_after_prefill = request->TurnGeneratedTokens();

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 13, 25});

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 4u);

  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 13);
  EXPECT_EQ(events[3].token, 25);
  for (const auto& event : events) {
    EXPECT_EQ(event.request, request);
    EXPECT_EQ(event.flags, EngineEventFlagToken);
  }
  ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
  EXPECT_EQ(engine.cache->prefix_commits[0].kept_tokens, 4u);
  EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 4);
  EXPECT_EQ(request->ProcessedSequenceLength(), length_after_prefill + 3);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 4);
}

TEST_F(EngineRunTest, SpeculativeTelemetryAggregatesAcceptanceLengths) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 21, 22});
  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);

  request->SetDraftTokens(std::vector<int32_t>{14, 15});
  engine.executor->SetVerifyRowTokens({24, 25, 26});
  ASSERT_EQ(engine.engine->Run(events), 1u);

  request->SetDraftTokens(std::vector<int32_t>{16});
  engine.executor->SetVerifyRowTokens({16, 26});
  ASSERT_EQ(engine.engine->Run(events), 2u);

  const auto stats = engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.target_forward_passes, 4u);
  EXPECT_EQ(stats.draft_forward_passes, 0u);
  EXPECT_EQ(stats.rounds, 3u);
  EXPECT_EQ(stats.draft_tokens_proposed, 6u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 5u);
  EXPECT_EQ(stats.draft_tokens_accepted, 3u);
  EXPECT_EQ(stats.zero_accept_rounds, 1u);
  EXPECT_EQ(stats.partial_accept_rounds, 1u);
  EXPECT_EQ(stats.full_accept_rounds, 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[0], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[2], 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 3.0f / 5.0f);
  EXPECT_FLOAT_EQ(stats.avg_draft_tokens_per_round, 2.0f);
}

TEST_F(EngineRunTest, SpeculativeOverflowCancellationFinishesLastTokenEvent) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 13, 25});

  const auto first = RunOne(*engine.engine);
  EXPECT_EQ(first.request, request);
  EXPECT_EQ(first.flags, EngineEventFlagToken);
  EXPECT_EQ(first.token, 11);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 2u);

  EXPECT_TRUE(request->Cancel(request->CurrentTurnId()));
  std::array<EngineEvent, 3> retained;
  ASSERT_EQ(engine.engine->Run(retained), 3u);
  EXPECT_EQ(retained[0].token, 12);
  EXPECT_EQ(retained[0].flags, EngineEventFlagToken);
  EXPECT_EQ(retained[1].token, 13);
  EXPECT_EQ(retained[1].flags, EngineEventFlagToken);
  EXPECT_EQ(retained[2].token, 25);
  EXPECT_EQ(
      retained[2].flags,
      EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(retained[2].finish_reason, GenerationFinishReason::Canceled);
  EXPECT_EQ(engine.executor->decoded_token_counts.size(), 2u);
}

TEST_F(EngineRunTest, CancelClearsPendingDraftsBeforeContinuation) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  request->SetDraftTokens(std::vector<int32_t>{11, 12});
  ASSERT_EQ(request->PendingDraftTokenCount(), 2u);

  EXPECT_TRUE(request->Cancel(request->CurrentTurnId()));
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  const auto canceled = RunOne(*engine.engine);
  EXPECT_EQ(canceled.request, request);
  EXPECT_EQ(canceled.flags, EngineEventFlagTurnFinished);
  EXPECT_EQ(canceled.finish_reason, GenerationFinishReason::Canceled);

  request->BeginTurn(
      std::array<int32_t, 1>{5}, std::optional<size_t>{1});
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  const size_t decode_calls_before =
      engine.executor->decoded_token_counts.size();
  const auto continued = RunOne(*engine.engine);

  EXPECT_EQ(continued.request, request);
  EXPECT_EQ(
      continued.flags,
      EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(continued.finish_reason, GenerationFinishReason::TurnLimit);
  ASSERT_EQ(
      engine.executor->decoded_token_counts.size(),
      decode_calls_before + 1);
  EXPECT_EQ(engine.executor->decoded_token_counts.back(), 2u);
}

TEST_F(EngineRunTest, SpeculativeRunStopsAtAcceptedEos) {
  model_->config_->model.eos_token_id = {0, 2};
  for (const int32_t eos : {0, 2}) {
    SCOPED_TRACE(::testing::Message() << "EOS " << eos);
    const int32_t filler = eos == 5 ? 6 : 5;
    auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
    engine.cache->SetMaxDraftTokensPerStep(3);

    auto request =
        CreateRequestWithPrompt(engine.engine, Prompt(10));
    ASSERT_EQ(RunOne(*engine.engine).request, request);
    const int64_t length_after_prefill = request->CurrentSequenceLength();
    const size_t generated_after_prefill = request->TurnGeneratedTokens();

    request->SetDraftTokens(std::vector<int32_t>{11, eos, 13});
    engine.executor->SetVerifyRowTokens({11, eos, 13, 25});

    const auto event = RunOne(*engine.engine);

    EXPECT_EQ(event.request, request);
    EXPECT_EQ(
        event.flags,
        EngineEventFlagToken | EngineEventFlagTurnFinished);
    EXPECT_EQ(event.token, 11);
    EXPECT_EQ(event.finish_reason, GenerationFinishReason::EosToken);
    EXPECT_EQ(event.terminal_token_id, eos);
    EXPECT_EQ(event.usage.prompt_tokens, Prompt(10).size());
    EXPECT_EQ(event.usage.generated_tokens, generated_after_prefill + 1);
    auto expected_tokens = Prompt(10);
    expected_tokens.insert(expected_tokens.end(), {filler, 11});
    EXPECT_EQ(std::vector<int32_t>(request->TokensCpu().begin(), request->TokensCpu().end()),
              expected_tokens);
    EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
    EXPECT_EQ(request->FinishReason(), GenerationFinishReason::EosToken);
    EXPECT_EQ(request->CurrentSequenceLength(), length_after_prefill + 1);
    EXPECT_EQ(request->ProcessedSequenceLength(), length_after_prefill + 1);
    EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 1);
    ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
    EXPECT_EQ(engine.cache->prefix_commits[0].kept_tokens, 2u);
  }
}

TEST_F(EngineRunTest, RolledBackSpeculativeRunLeavesProposalPendingAndRetryable) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const auto committed = request->Snapshot();
  const size_t generated_after_prefill = request->TurnGeneratedTokens();

  request->SetDraftTokens(std::vector<int32_t>{11, 12});
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::PostProcessing);

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);
  EXPECT_EQ(request->Snapshot().current_sequence_length,
            committed.current_sequence_length);
  EXPECT_EQ(request->Snapshot().processed_sequence_length,
            committed.processed_sequence_length);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill);
  EXPECT_EQ(request->PendingDraftTokenCount(), 2u);
  EXPECT_EQ(request->AcceptedDraftTokenCount(), 0u);
  EXPECT_TRUE(engine.cache->prefix_commits.empty());

  engine.executor->SetVerifyRowTokens({11, 12, 25});
  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 25);
  for (const auto& event : events) {
    EXPECT_EQ(event.request, request);
    EXPECT_EQ(event.flags, EngineEventFlagToken);
  }
  EXPECT_EQ(request->TurnGeneratedTokens(), generated_after_prefill + 3);
}

TEST_F(EngineRunTest, RolledBackSampledSpeculativeRunRestoresRequestState) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto control = std::make_shared<RequestPostProcessingControl>();
  FailingPostProcessingDevice device{*model_->p_device_scoring_, control};
  ScopedScoringDevice scoped_device{*model_, device};
  TurnOptions sampled_options;
  sampled_options.max_generated_tokens = 4;
  sampled_options.do_sample = true;
  sampled_options.top_k = 3;
  sampled_options.temperature = 0.01f;
  sampled_options.seed = 1234;
  auto sampled =
      CreateRequestWithPrompt(engine.engine, Prompt(10), sampled_options);
  control->target_search_index = 1;
  auto failing = CreateRequestWithPrompt(engine.engine, Prompt(20));

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);
  const auto before = sampled->Snapshot();

  sampled->SetDraftTokens(std::array<int32_t, 2>{11, 12});
  engine.executor->SetVerifyRowTokens({11, 12, 21, filler});
  control->fail = true;
  const auto retryable = RunOne(*engine.engine);
  EXPECT_EQ(retryable.flags, EngineEventFlagRetryable);

  const auto restored = sampled->Snapshot();
  EXPECT_EQ(restored.current_sequence_length,
            before.current_sequence_length);
  EXPECT_EQ(restored.processed_sequence_length,
            before.processed_sequence_length);
  EXPECT_EQ(sampled->PendingDraftTokenCount(), 2u);

  control->fail = false;
  ASSERT_EQ(engine.engine->Run(events), 4u);
  ASSERT_TRUE(sampled->IsTurnComplete());
}

TEST_F(EngineRunTest, RolledBackTerminalDraftCanRetryWithoutProposal) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto control = std::make_shared<RequestPostProcessingControl>();
  FailingPostProcessingDevice device{*model_->p_device_scoring_, control};
  ScopedScoringDevice scoped_device{*model_, device};
  auto first = CreateEngineRequest(engine.engine);
  first->BeginTurn(Prompt(10), std::optional<size_t>{2});
  control->target_search_index = 1;
  auto second = CreateEngineRequest(engine.engine);
  second->BeginTurn(Prompt(20));

  std::array<EngineEvent, 2> initial;
  ASSERT_EQ(engine.engine->Run(initial), 2u);
  ASSERT_EQ(first->TurnGeneratedTokens(), 1u);

  first->SetDraftTokens(std::array<int32_t, 1>{11});
  engine.executor->SetVerifyRowTokens({11, filler, filler});
  control->fail = true;

  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);
  EXPECT_FALSE(first->DraftVerificationCompletedGeneration());
  EXPECT_EQ(first->PendingDraftTokenCount(), 1u);

  first->SetDraftTokens(std::span<const int32_t>{});
  engine.executor->SetVerifyRowTokens({filler, filler});
  control->fail = false;
  std::array<EngineEvent, 2> retried;
  ASSERT_EQ(engine.engine->Run(retried), 2u);
  EXPECT_EQ(retried[0].request, first);
  EXPECT_EQ(retried[0].token, filler);
  EXPECT_EQ(retried[0].flags,
            EngineEventFlagToken | EngineEventFlagTurnFinished);
  EXPECT_EQ(retried[0].finish_reason, GenerationFinishReason::TurnLimit);
}

TEST_F(EngineRunTest, DraftsRequireRollbackAndPerTokenLogitsCapabilities) {
  auto engine =
      MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));
  auto request = CreateEngineRequest(engine.engine);

  EXPECT_EQ(engine.engine->MaxDraftTokensPerStep(), 0u);
  EXPECT_THROW(
      request->SetDraftTokens(std::vector<int32_t>{11}),
      std::runtime_error);

  engine.cache->SetMaxDraftTokensPerStep(3);
  engine.executor->SetSupportsDraftVerification(false);
  EXPECT_EQ(engine.engine->MaxDraftTokensPerStep(), 0u);
  EXPECT_THROW(
      request->SetDraftTokens(std::vector<int32_t>{11}),
      std::runtime_error);
}

TEST_F(EngineRunTest, DraftProposalRequiresDecodeReadyRequest) {
  // A model-configured chunk size leaves the prompt half-prefilled after the first step, which is
  // exactly the state a draft proposal must be rejected in.
  model_ = LoadDummyDecoderModelWithChunking(/*chunk_size=*/2);
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  EXPECT_THROW(
      request->SetDraftTokens(std::vector<int32_t>{11, 12}),
      std::runtime_error);

  std::array<EngineEvent, 1> storage;
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 1u);
  EXPECT_EQ(engine.executor->decoded_token_counts[0], 2u);
  EXPECT_TRUE(engine.cache->prefix_commits.empty());

  ASSERT_EQ(engine.engine->Run(storage), 1u);
  EXPECT_EQ(storage[0].request, request);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[1], 1u);
}

TEST_F(EngineRunTest, InvalidDraftReplacementPreservesPendingProposal) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);

  auto request =
      CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  request->SetDraftTokens(std::vector<int32_t>{11, 12});

  EXPECT_THROW(
      request->SetDraftTokens(std::vector<int32_t>{11, 12, 13, 14}),
      std::runtime_error);
  EXPECT_EQ(request->PendingDraftTokenCount(), 2u);

  engine.executor->SetVerifyRowTokens({11, 12, 25});
  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_EQ(events[0].token, 11);
  EXPECT_EQ(events[1].token, 12);
  EXPECT_EQ(events[2].token, 25);
}

TEST_F(EngineRunTest, MtpPlanningFailureCommitsTargetStepWithoutDrafts) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeMtpDoublesEngine(model_, filler);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_GT(request->PendingDraftTokenCount(), 0u);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
  const auto before_abort = request->Snapshot();
  const int draft_calls_before_abort = engine.mtp_executor->decode_calls;

  // MTP drafting is optional acceleration: a recoverable head failure must release only MTP state
  // and still let the mandatory target step commit.
  engine.mtp_cache->ThrowPlanningBadAllocOnce();
  const size_t degraded_count = engine.engine->Run(storage);
  ASSERT_GT(degraded_count, 0u);
  EXPECT_EQ(storage.front().request, request);
  EXPECT_NE(storage.front().flags & EngineEventFlagToken, 0u);
  EXPECT_GT(request->Snapshot().current_sequence_length,
            before_abort.current_sequence_length);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().standard_fallback_steps, 1u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 1u);

  // The next step drafts again from the restored shadow.
  ASSERT_GT(engine.engine->Run(storage), 0u);
  EXPECT_GT(request->PendingDraftTokenCount(), 0u);
  EXPECT_GT(engine.mtp_executor->decode_calls, draft_calls_before_abort);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().standard_fallback_steps, 1u);
}

TEST_F(EngineRunTest, MtpUsesExportedHiddenStateWidth) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  const int64_t exported_hidden_width = model_->config_->model.decoder.hidden_size * 2;
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5, exported_hidden_width);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  EXPECT_NE(storage.front().flags & EngineEventFlagFailed, EngineEventFlagFailed);
  EXPECT_GT(request->PendingDraftTokenCount(), 0u);
  EXPECT_GT(engine.mtp_executor->decode_calls, 0);
}

TEST(EngineGraphKeyTest, SessionModeStageAndExtraLayoutHaveIndependentComponents) {
  ExecutionContext context;
  context.block_table_columns = 16;
  context.fixed_state_binding_key = 7;
  context.fixed_state_binding_domain = 3;
  context.extra_binding_layout_key = 11;
  std::array<int, 2> sessions{};
  context.decoder_session = reinterpret_cast<OrtSession*>(&sessions[0]);
  const auto key = SimpleDecoder::GraphKeyForContext(2, 1, context);
  ASSERT_TRUE(key);
  EXPECT_EQ((*key)[0], 2u);
  EXPECT_EQ((*key)[1], 1u);
  EXPECT_EQ((*key)[3], 7u);
  EXPECT_EQ((*key)[4], 3u);
  EXPECT_EQ((*key)[5], reinterpret_cast<size_t>(context.decoder_session));
  EXPECT_EQ((*key)[6], 0u);
  EXPECT_EQ((*key)[7], 11u);
  GraphAnnotationIds ids;
  const auto initial = ids.Id(*key);
  context.decoder_session = reinterpret_cast<OrtSession*>(&sessions[1]);
  EXPECT_NE(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
  context.decoder_session = reinterpret_cast<OrtSession*>(&sessions[0]);
  context.indexshare_decode = true;
  EXPECT_NE(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
  context.indexshare_decode = false;
  context.fixed_state_binding_domain = 4;
  EXPECT_NE(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
  context.fixed_state_binding_domain = 3;
  context.extra_binding_layout_key = 12;
  EXPECT_NE(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
  context.extra_binding_layout_key = 11;
  context.fixed_state_binding_key = 8;  // Fixed-state update/control layout changed.
  EXPECT_NE(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
  context.fixed_state_binding_key = 7;
  EXPECT_EQ(ids.Id(*SimpleDecoder::GraphKeyForContext(2, 1, context)), initial);
}

TEST(EngineGraphKeyTest, UnknownExternalExtraAndFixedLayoutsRunEager) {
  ExecutionContext context;
  context.block_table_columns = 8;
  std::array<OrtValue*, 1> extra{nullptr};
  context.extra_inputs = extra;
  EXPECT_FALSE(SimpleDecoder::GraphKeyForContext(1, 1, context));
  context.extra_binding_layout_key = 123;
  EXPECT_TRUE(SimpleDecoder::GraphKeyForContext(1, 1, context));
  context.extra_inputs = {};
  context.extra_binding_layout_key = 0;
  std::array<FixedStateBinding, 1> fixed{};
  context.fixed_state_bindings = fixed;
  EXPECT_FALSE(SimpleDecoder::GraphKeyForContext(1, 1, context));
  context.fixed_state_binding_key = 5;
  EXPECT_TRUE(SimpleDecoder::GraphKeyForContext(1, 1, context));
}

TEST_F(EngineRunTest, IndexShareClampsRequestBudgetToSmallExportedCapacity) {
  for (int capacity : {1, 2}) {
    model_ = LoadSyntheticPagedMtpModel();
    const int32_t eos = EosToken(*model_);
    auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5, 0, capacity);
    engine.mtp_executor->SetExecutionCallback(
        [](ExecutionContext& context) { WriteIndexShareOutputs(context); });
    auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
    std::array<EngineEvent, 8> events;
    ASSERT_GT(engine.engine->Run(events), 0u);
    EXPECT_EQ(request->PendingDraftTokenCount(), static_cast<size_t>(capacity));
    EXPECT_EQ(engine.mtp_executor->decode_calls, capacity);
    EXPECT_EQ(EngineRunTestAccess::Health(*engine.engine), EngineHealth::Healthy);
    EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 0u);
  }
}

TEST_F(EngineRunTest, IndexShareMergeStatusRollsBackShadowAndCommitsTarget) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5, 0, 3);
  bool fail_merge = false;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    WriteIndexShareOutputs(context, fail_merge && context.indexshare_decode ? 1 : 0);
  });
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  std::array<EngineEvent, 8> events;
  ASSERT_GT(engine.engine->Run(events), 0u);
  const auto shadow_before = EngineRunTestAccess::MtpShadowLengths(*engine.engine, *request);
  const auto length_before = request->CurrentSequenceLength();
  fail_merge = true;
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_GT(request->CurrentSequenceLength(), length_before);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  EXPECT_EQ(EngineRunTestAccess::MtpShadowLengths(*engine.engine, *request), shadow_before);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
  EXPECT_EQ(EngineRunTestAccess::Health(*engine.engine), EngineHealth::Healthy);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 1u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().standard_fallback_steps, 1u);
  fail_merge = false;
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 3u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 1u);
}

TEST_F(EngineRunTest, IndexSharePartialAcceptanceReseedsSelectionFromAcceptedSuffix) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  const int32_t draft = eos == 5 ? 6 : 5;
  const int32_t correction = eos == 7 ? 8 : 7;
  auto engine = MakeMtpDoublesEngine(model_, draft, 0, 3);
  std::vector<int32_t> starts;
  std::vector<int32_t> seeds;
  std::vector<size_t> packed_rows;
  std::map<std::pair<size_t, size_t>, size_t> stage_layouts;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    if (context.indexshare_decode) {
      ASSERT_NE(context.extra_binding_layout_key, 0u);
      const auto stage = context.fixed_state_binding_domain;
      context.block_table_columns = 8;  // The recording executor bypasses the cache's column setup.
      const auto key = SimpleDecoder::GraphKeyForContext(1, 1, context);
      ASSERT_TRUE(key);
      EXPECT_EQ((*key)[4], stage);
      EXPECT_EQ((*key)[7], context.extra_binding_layout_key);
      // Packed extend geometry can change after partial acceptance, but repeated geometry reuses
      // the same stage layout instead of creating per-step pointer/shape hashes.
      const auto identity = std::pair{stage, packed_rows.back()};
      const auto layout = stage_layouts.emplace(identity, context.extra_binding_layout_key).first;
      EXPECT_EQ(layout->second, context.extra_binding_layout_key);
      starts.push_back(context.extra_inputs[5]->GetTensorData<int32_t>()[0]);
      seeds.push_back(context.extra_inputs[2]->GetTensorData<int32_t>()[0]);
      EXPECT_EQ(context.extra_inputs[3]->GetTensorData<int32_t>()[0], 4);
    } else {
      packed_rows.push_back(context.plan->token_count);
    }
    WriteIndexShareOutputs(context);
  });
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  std::array<EngineEvent, 8> events;
  ASSERT_GT(engine.engine->Run(events), 0u);
  const auto initial_length = request->CurrentSequenceLength();
  engine.executor->SetVerifyRowTokens({draft, correction, correction, correction});
  ASSERT_EQ(engine.engine->Run(events), 2u);
  EXPECT_EQ(request->CurrentSequenceLength(), initial_length + 2);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().partial_accept_rounds, 1u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 3u);
  const auto cached_views = EngineRunTestAccess::IndexShareViewCount(*engine.engine);
  engine.executor->SetVerifyRowTokens({});
  engine.executor->SetForcedToken(correction);
  ASSERT_EQ(engine.engine->Run(events), 1u);
  EXPECT_EQ(packed_rows, (std::vector<size_t>{1, 2, 1}));
  EXPECT_EQ(starts, (std::vector<int32_t>{1, 1, 3, 3, 4, 4}));
  EXPECT_EQ(seeds, (std::vector<int32_t>{0, 0, 100, 100, 0, 0}));
  EXPECT_EQ(stage_layouts.size(), 4u);
  EXPECT_EQ(EngineRunTestAccess::IndexShareViewCount(*engine.engine), cached_views);
}

TEST_F(EngineRunTest, IndexShareHeadFailureFencesLocalIoBeforeRollback) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5, 0, 3);
  CountingCudaDevice scoring(DeviceType::CPU);
  ScopedScoringDevice scoring_guard(EngineRunTestAccess::MtpModel(*engine.engine), scoring);
  bool fail_head = true;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    WriteIndexShareOutputs(context);
    if (fail_head && context.indexshare_decode)
      throw std::runtime_error("Injected IndexShare stage failure.");
  });
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  std::array<EngineEvent, 8> events;
  ASSERT_GT(engine.engine->Run(events), 0u);
  // Stage-local I/O and outer packed/pending I/O each fence before unwinding; rollback fences again.
  EXPECT_GE(scoring.state->synchronize_calls, 3u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 1u);
  EXPECT_EQ(EngineRunTestAccess::Health(*engine.engine), EngineHealth::Healthy);
  fail_head = false;
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 3u);
}

TEST_F(EngineRunTest, IndexShareCachesStageViewsForVaryingActiveBatchAndLayout) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5, 0, 3);
  const std::array<int64_t, 2> shape{2, 1};
  auto input = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(), shape, Ort::TypeToTensorType<float>);
  auto output = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(), shape, Ort::TypeToTensorType<float>);
  input->GetTensorMutableData<float>()[0] = 10.0f;
  input->GetTensorMutableData<float>()[1] = 20.0f;
  FixedStateBinding binding{};
  binding.input = input.get();
  binding.output = output.get();
  engine.mtp_cache->SetFixedStateBindings({binding});
  std::map<std::pair<size_t, size_t>, std::pair<OrtValue*, OrtValue*>> stage_views;
  std::map<std::pair<size_t, size_t>, OrtValue*> selection_views;
  std::vector<std::vector<float>> observed;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    WriteIndexShareOutputs(context);
    ASSERT_EQ(context.fixed_state_bindings.size(), 1u);
    const auto& current = context.fixed_state_bindings.front();
    const size_t rows = context.plan->requests.size();
    const auto* values = current.input->GetTensorData<float>();
    observed.emplace_back(values, values + rows);
    for (size_t row = 0; row < rows; ++row)
      current.output->GetTensorMutableData<float>()[row] = values[row] + 1.0f;
    if (context.indexshare_decode) {
      EXPECT_GE(context.fixed_state_binding_domain, 3u);
      const auto key = std::pair{context.fixed_state_binding_domain, rows};
      const auto tensors = std::pair{current.input, current.output};
      const auto it = stage_views.emplace(key, tensors).first;
      EXPECT_EQ(it->second, tensors);
      const auto selection = selection_views.emplace(key, context.extra_outputs[0]).first;
      EXPECT_EQ(selection->second, context.extra_outputs[0]);
    }
  });
  TurnOptions short_turn;
  short_turn.max_generated_tokens = 4;
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10), short_turn);
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  std::array<EngineEvent, 8> events;
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(first->PendingDraftTokenCount(), 2u);
  EXPECT_EQ(second->PendingDraftTokenCount(), 3u);
  EXPECT_EQ(observed, (std::vector<std::vector<float>>{{10, 20}, {11, 21}, {22}}));
  EXPECT_FALSE(EngineRunTestAccess::HasGenericMtpBanks(*engine.engine));
  EXPECT_EQ(output->GetTensorData<float>()[0], 11.0f);
  EXPECT_EQ(output->GetTensorData<float>()[1], 21.0f);
  ASSERT_TRUE(first->Cancel(first->CurrentTurnId()));
  // Drain the cancellation event before the next target step.
  ASSERT_GT(engine.engine->Run(events), 0u);
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(second->PendingDraftTokenCount(), 3u);
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(second->PendingDraftTokenCount(), 3u);
  EXPECT_EQ(stage_views.size(), 3u);  // stage 1: batch 2/1; stage 2: batch 1.
  EXPECT_FALSE(EngineRunTestAccess::HasGenericMtpBanks(*engine.engine));
}

TEST_F(EngineRunTest, IndexShareCancelAndRewindDropShadowAndReplay) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeMtpDoublesEngine(model_, filler, 0, 2);
  engine.mtp_executor->SetExecutionCallback(
      [](ExecutionContext& context) { WriteIndexShareOutputs(context); });
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  std::array<EngineEvent, 8> events;
  ASSERT_GT(engine.engine->Run(events), 0u);
  ASSERT_EQ(request->PendingDraftTokenCount(), 2u);
  ASSERT_TRUE(request->Cancel(request->CurrentTurnId()));
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  ASSERT_GT(engine.engine->Run(events), 0u);
  request->RewindToStartOfTurn(1);
  EXPECT_EQ(request->CurrentSequenceLength(), 0);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  request->BeginTurn(std::array<int32_t, 1>{7});
  ASSERT_GT(engine.engine->Run(events), 0u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
  EXPECT_EQ(request->PendingDraftTokenCount(), 2u);
  EXPECT_EQ(EngineRunTestAccess::Health(*engine.engine), EngineHealth::Healthy);
}

TEST_F(EngineRunTest, MtpChainCarriesFixedStateWithoutOverwritingCommitState) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  const std::array<int64_t, 2> shape{1, 1};
  auto input = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(),
                                      shape, Ort::TypeToTensorType<float>);
  auto output = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(),
                                       shape, Ort::TypeToTensorType<float>);
  input->GetTensorMutableData<float>()[0] = 0.0f;
  output->GetTensorMutableData<float>()[0] = -1.0f;
  FixedStateBinding binding{};
  binding.input = input.get();
  binding.output = output.get();
  engine.mtp_cache->SetFixedStateBindings({binding});
  std::vector<float> observed_inputs;
  std::vector<const OrtValue*> chain_inputs;
  std::vector<const OrtValue*> chain_outputs;
  std::vector<size_t> chain_domains;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.fixed_state_bindings.size(), 1u);
    const auto& current = context.fixed_state_bindings.front();
    if (context.fixed_state_binding_domain != 0) {
      ASSERT_NE(context.plan, nullptr);
      EXPECT_TRUE(context.plan->graph_capture_eligible);
      chain_inputs.push_back(current.input);
      chain_outputs.push_back(current.output);
      chain_domains.push_back(context.fixed_state_binding_domain);
    }
    observed_inputs.push_back(current.input->GetTensorData<float>()[0]);
    current.output->GetTensorMutableData<float>()[0] =
        static_cast<float>(observed_inputs.size());
  });
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(request->PendingDraftTokenCount(), 3u);
  EXPECT_EQ(observed_inputs, (std::vector<float>{0.0f, 1.0f, 2.0f}));
  EXPECT_EQ(input->GetTensorData<float>()[0], 0.0f);
  EXPECT_EQ(output->GetTensorData<float>()[0], 1.0f);
  ASSERT_EQ(chain_inputs.size(), 2u);
  EXPECT_EQ(chain_outputs[0], chain_inputs[1]);
  EXPECT_EQ(chain_outputs[1], chain_inputs[0]);
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(chain_inputs.size(), 4u);
  EXPECT_EQ(chain_inputs[0], chain_inputs[2]);
  EXPECT_EQ(chain_inputs[1], chain_inputs[3]);
  EXPECT_EQ(chain_outputs[0], chain_outputs[2]);
  EXPECT_EQ(chain_outputs[1], chain_outputs[3]);
  EXPECT_EQ(chain_domains, (std::vector<size_t>{1, 2, 1, 2}));
}

TEST_F(EngineRunTest, MtpChainSelectsFixedStateRowsForDifferentDraftWidths) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  const std::array<int64_t, 2> shape{2, 1};
  auto input = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(),
                                      shape, Ort::TypeToTensorType<float>);
  auto output = OrtValue::CreateTensor(model_->p_device_inputs_->GetAllocator(),
                                       shape, Ort::TypeToTensorType<float>);
  input->GetTensorMutableData<float>()[0] = 10.0f;
  input->GetTensorMutableData<float>()[1] = 20.0f;
  FixedStateBinding binding{};
  binding.input = input.get();
  binding.output = output.get();
  engine.mtp_cache->SetFixedStateBindings({binding});
  std::vector<std::vector<float>> observed_inputs;
  engine.mtp_executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.fixed_state_bindings.size(), 1u);
    const auto& current = context.fixed_state_bindings.front();
    const size_t rows = current.input->GetTensorTypeAndShapeInfo()->GetElementCount();
    const auto* values = current.input->GetTensorData<float>();
    observed_inputs.emplace_back(values, values + rows);
    for (size_t row = 0; row < rows; ++row) {
      current.output->GetTensorMutableData<float>()[row] = values[row] + 1.0f;
    }
  });
  TurnOptions short_turn;
  short_turn.max_generated_tokens = 4;
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10), short_turn);
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(first->PendingDraftTokenCount(), 2u);
  ASSERT_EQ(second->PendingDraftTokenCount(), 3u);
  EXPECT_EQ(observed_inputs, (std::vector<std::vector<float>>{{10.0f, 20.0f}, {11.0f, 21.0f}, {22.0f}}));
  EXPECT_EQ(output->GetTensorData<float>()[0], 11.0f);
  EXPECT_EQ(output->GetTensorData<float>()[1], 21.0f);
}

TEST_F(EngineRunTest, PersistentMtpFailureKeepsTheRequestAdvancing) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  // A head failure that never clears must degrade to ordinary decoding instead of livelocking on
  // a rolled back target step that commits no progress.
  engine.mtp_cache->ThrowPlanningBadAllocAlways();
  std::array<EngineEvent, 8> storage;
  int64_t previous_length = request->Snapshot().current_sequence_length;
  constexpr int kSteps = 5;
  for (int step = 0; step < kSteps; ++step) {
    const size_t count = engine.engine->Run(storage);
    ASSERT_EQ(count, 1u);
    ASSERT_EQ(storage.front().request, request);
    ASSERT_NE(storage.front().flags & EngineEventFlagToken, 0u);
    const int64_t length = request->Snapshot().current_sequence_length;
    EXPECT_GT(length, previous_length);
    previous_length = length;
    EXPECT_EQ(request->PendingDraftTokenCount(), 0u);
  }
  EXPECT_EQ(engine.engine->GetSpeculativeStats().standard_fallback_steps, 3u);
  EXPECT_EQ(engine.engine->GetSpeculativeStats().mtp_failures, 3u);
  EXPECT_EQ(engine.mtp_cache->plan_step_resources_calls, 3);
}

TEST_F(EngineRunTest, ContinuationDropsTheMtpShadowFromThePreviousTurn) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  engine.executor->SetForcedToken(eos);
  bool turn_finished = false;
  for (int attempt = 0; attempt < 8 && !turn_finished; ++attempt) {
    const size_t count = engine.engine->Run(storage);
    for (size_t i = 0; i < count; ++i) {
      turn_finished |= (storage[i].flags & EngineEventFlagTurnFinished) != 0;
    }
  }
  ASSERT_TRUE(turn_finished);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  // The new turn appends a prompt the shadow never sees, so keeping it would leave the shadow a
  // concatenation of generated tokens across turns with the intervening prompt missing.
  request->BeginTurn(Prompt(4));
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);

  engine.executor->SetForcedToken(eos == 5 ? 6 : 5);
  ASSERT_GT(engine.engine->Run(storage), 0u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
}

TEST_F(EngineRunTest, CancelDropsTheMtpShadow) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  EXPECT_TRUE(request->Cancel(request->CurrentTurnId()));
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);
}

TEST_F(EngineRunTest, RewindDropsTheMtpShadowAndRebuildsAfterReplay) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeMtpDoublesEngine(model_, filler);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(engine.cache->AllocatedCount(), 1u);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  engine.executor->SetForcedToken(eos);
  bool turn_finished = false;
  for (int attempt = 0; attempt < 8 && !turn_finished; ++attempt) {
    const size_t count = engine.engine->Run(storage);
    for (size_t i = 0; i < count; ++i) {
      turn_finished |=
          (storage[i].flags & EngineEventFlagTurnFinished) != 0;
    }
  }
  ASSERT_TRUE(turn_finished);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  request->RewindToStartOfTurn(1);
  EXPECT_EQ(request->CurrentSequenceLength(), 0);
  EXPECT_EQ(request->ProcessedSequenceLength(), 0);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);

  engine.executor->SetForcedToken(filler);
  request->BeginTurn(std::array<int32_t, 1>{7});
  ASSERT_GT(engine.engine->Run(storage), 0u);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
}

TEST_F(EngineRunTest, MtpCleanupFailureLeavesCancellationRetryable) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  ASSERT_EQ(engine.mtp_cache->AllocatedCount(), 1u);
  const uint64_t turn_id = request->CurrentTurnId();

  engine.mtp_cache->ThrowDeallocateFailureOnce();
  EXPECT_THROW(request->Cancel(turn_id), std::bad_alloc);
  EXPECT_EQ(request->Status(), RequestStatus::Active);
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 1u);

  EXPECT_TRUE(request->Cancel(turn_id));
  EXPECT_EQ(engine.mtp_cache->AllocatedCount(), 0u);
}

TEST_F(EngineRunTest, SpeculativeStatsRejectOffOwnerThreadReads) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));

  std::exception_ptr off_thread_error;
  std::thread off_owner_thread([&] {
    try {
      static_cast<void>(engine.engine->GetSpeculativeStats());
    } catch (...) {
      off_thread_error = std::current_exception();
    }
  });
  off_owner_thread.join();

  ASSERT_NE(off_thread_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_error), std::runtime_error);
}

TEST_F(EngineRunTest, CapabilitiesRejectOffOwnerThreadReads) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, EosToken(*model_));

  std::exception_ptr off_thread_error;
  std::thread off_owner_thread([&] {
    try {
      static_cast<void>(engine.engine->GetCapabilities());
    } catch (...) {
      off_thread_error = std::current_exception();
    }
  });
  off_owner_thread.join();

  ASSERT_NE(off_thread_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_error), std::runtime_error);
}

TEST_F(EngineRunTest, PrefixCacheStatsRejectOffOwnerThreadReads) {
  model_ = LoadSyntheticPagedModel();
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));

  std::exception_ptr off_thread_error;
  std::thread off_owner_thread([&] {
    try {
      static_cast<void>(engine.engine->PrefixCacheStats());
    } catch (...) {
      off_thread_error = std::current_exception();
    }
  });
  off_owner_thread.join();

  ASSERT_NE(off_thread_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_error), std::runtime_error);
}

TEST_F(EngineRunTest, MtpRollbackFailureMarksEngineUnhealthy) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(
      model_, eos == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));

  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_GT(request->PendingDraftTokenCount(), 0u);
  engine.mtp_cache->ThrowReleaseFailureOnce();
  engine.mtp_executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableDuringExecution);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineExecutionFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

namespace {

// Captures whatever the Engine constructor logs while building an MTP-hosted engine.
std::string CapturedMtpEngineWarnings(const std::shared_ptr<Model>& model, int32_t forced_token) {
  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() /
      ("mtp_engine_warning_" + std::to_string(reinterpret_cast<uintptr_t>(model.get())) + ".log");
  std::filesystem::remove(log_path);
  SetLogString("filename", log_path.string());
  SetLogBool("enabled", true);
  SetLogBool("warning", true);

  {
    auto engine = MakeMtpDoublesEngine(model, forced_token);
  }

  SetLogString("filename", "");
  SetLogBool("enabled", false);
  std::ifstream stream{log_path};
  std::stringstream contents;
  contents << stream.rdbuf();
  stream.close();
  std::filesystem::remove(log_path);
  return contents.str();
}

}  // namespace

TEST_F(EngineRunTest, EngineHostedMtpWarnsWhenTheConfiguredDraftWidthIsClamped) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t filler = EosToken(*model_) == 5 ? 6 : 5;

  // MakeMtpDoublesEngine caps the cache manager at 3, which is what a step can actually verify.
  model_->config_->speculative.max_draft_tokens = 3;
  EXPECT_EQ(CapturedMtpEngineWarnings(model_, filler), "");

  model_->config_->speculative.max_draft_tokens = 16;
  const std::string warnings = CapturedMtpEngineWarnings(model_, filler);
  EXPECT_NE(warnings.find("speculative.max_draft_tokens is 16"), std::string::npos);
  // One warning naming the real width, not one per contributing bound.
  EXPECT_NE(warnings.find("each step will draft only 3 tokens"), std::string::npos);
  EXPECT_EQ(warnings.find("16 tokens"), std::string::npos);
}

TEST_F(EngineRunTest, EngineHostedMtpClampsTheConfiguredDraftWidth) {
  model_ = LoadSyntheticPagedMtpModel();
  model_->config_->speculative.max_draft_tokens = 16;
  auto engine = MakeMtpDoublesEngine(model_, EosToken(*model_) == 5 ? 6 : 5);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));

  std::array<EngineEvent, 8> storage;
  ASSERT_GT(engine.engine->Run(storage), 0u);
  EXPECT_EQ(engine.engine->MaxDraftTokensPerStep(), 3u);
  EXPECT_GT(request->PendingDraftTokenCount(), 0u);
  EXPECT_LE(request->PendingDraftTokenCount(), 3u);
}

// ---------------------------------------------------------------------------------------------
// Composite decoder-state transactions (paged KV + fixed state pool)
//
// These wire the real PagedCacheManager (real PagedKeyValueCache and real FixedStatePool) over the
// recording model-executor double. The executor fabricates logits and never runs the ONNX graph, so
// the fixed state tensors are inspected and written by the execution callback in physical row order.
// ---------------------------------------------------------------------------------------------

TEST_F(EngineRunTest, RewindRejectsUndrainedEventsForOnlyThatRequest) {
  auto engine =
      MakeDoublesEngine(model_, /*capacity=*/2, EosToken(*model_));
  auto first = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(
      engine.engine, Prompt(20));

  const auto first_event = RunOne(*engine.engine);
  ASSERT_EQ(first_event.request, first);
  ASSERT_TRUE(first->IsTurnComplete());
  ASSERT_TRUE(second->IsTurnComplete());
  const auto second_before = second->Snapshot();

  EXPECT_THROW(second->RewindToStartOfTurn(1), std::runtime_error);
  const auto second_rejected = second->Snapshot();
  EXPECT_EQ(second_rejected.current_sequence_length,
            second_before.current_sequence_length);
  EXPECT_EQ(second_rejected.processed_sequence_length,
            second_before.processed_sequence_length);

  // The retained event belongs only to the second Request, so it does not prevent rewinding the
  // first Request whose terminal event was already delivered.
  EXPECT_NO_THROW(first->RewindToStartOfTurn(1));
  EXPECT_EQ(first->CurrentSequenceLength(), 0);
  EXPECT_EQ(RunOne(*engine.engine).request, second);

  EXPECT_NO_THROW(second->RewindToStartOfTurn(1));
  EXPECT_EQ(second->CurrentSequenceLength(), 0);
  EXPECT_FALSE(engine.engine->HasPendingRequests());
  EXPECT_EQ(RunOne(*engine.engine).flags,
            EngineEventFlagNone);
}

TEST_F(EngineRunTest, RewindRejectsFailedRequestWithoutMutation) {
  auto engine =
      MakeDoublesEngine(model_, /*capacity=*/1, /*forced_token=*/5);
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  engine.cache->SetUnserviceableRequest(request);
  const auto failure = RunOne(*engine.engine);
  ASSERT_EQ(failure.request, request);
  ASSERT_NE(failure.flags & EngineEventFlagFailed, 0u);
  ASSERT_EQ(request->FinishReason(),
            GenerationFinishReason::Failed);
  const auto before = request->Snapshot();

  EXPECT_THROW(request->RewindToStartOfTurn(1), std::runtime_error);

  const auto after = request->Snapshot();
  EXPECT_EQ(after.status, before.status);
  EXPECT_EQ(after.current_sequence_length,
            before.current_sequence_length);
  EXPECT_EQ(after.processed_sequence_length,
            before.processed_sequence_length);
}

TEST_F(EngineRunTest, FailedReplayCannotBeginAnotherTurn) {
  auto engine =
      MakeDoublesEngine(model_, /*capacity=*/1, EosToken(*model_));
  auto request = CreateRequestWithPrompt(
      engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_TRUE(request->IsTurnComplete());

  request->RewindToStartOfTurn(1);
  request->BeginTurn(Prompt(20));
  engine.cache->SetUnserviceableRequest(request);
  const auto failure = RunOne(*engine.engine);
  ASSERT_EQ(failure.request, request);
  ASSERT_EQ(failure.error_code, EngineErrorCode::RequestUnserviceable);
  ASSERT_EQ(request->FinishReason(), GenerationFinishReason::Failed);

  engine.cache->SetUnserviceableRequest({});
  EXPECT_THROW(request->BeginTurn(Prompt(30)), std::runtime_error);
  EXPECT_FALSE(engine.engine->HasPendingRequests());
}

// A turn canceled before it made progress restarts through Engine::BeginTurn, which enrolls the request with the scheduler
// again. The dynamic scheduler still holds it, so the restarted turn must run once and not fail on a duplicate candidate.
TEST_F(EngineRunTest, DynamicCanceledUnstartedTurnRestartsAndRunsOnce) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, /*forced_token=*/5);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_TRUE(request->Cancel(request->CurrentTurnId()));
  const auto canceled = RunOne(*engine.engine);
  ASSERT_EQ(canceled.request, request);
  ASSERT_EQ(canceled.finish_reason, GenerationFinishReason::Canceled);
  ASSERT_TRUE(request->IsRestartableCanceledTurn());

  request->BeginTurn(Prompt(20), std::optional<size_t>{1});

  const auto event = RunOne(*engine.engine);
  ASSERT_EQ(event.request, request);
  EXPECT_EQ(event.flags & EngineEventFlagFailed, 0u);
  EXPECT_EQ(event.token, 5);
  EXPECT_NE(event.flags & EngineEventFlagTurnFinished, 0u);
  EXPECT_EQ(engine.cache->AllocatedCount(), 1u);
  EXPECT_FALSE(engine.engine->HasPendingRequests());
}

TEST_F(EngineRunTest, DynamicCompositeRewindReleasesAndRebuildsAllState) {
  model_ = LoadSyntheticCompositeModel();
  auto engine =
      MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  engine.executor->SetExecutionCallback(
      [](ExecutionContext& context) {
        for (const auto& binding :
             context.fixed_state_bindings) {
          FillFixedOutputRow(binding, 0, 7.0f);
        }
      });
  const auto prompt = Prompt(10);
  auto request = CreateEngineRequest(
      engine.engine);
  request->BeginTurn(prompt, std::optional<size_t>{1});

  EngineEvent first_event;
  while (engine.engine->HasPendingRequests() &&
         first_event.flags == EngineEventFlagNone) {
    first_event = RunOne(*engine.engine);
  }
  ASSERT_EQ(first_event.request, request);
  ASSERT_TRUE(request->IsTurnComplete());
  const auto before_cache = engine.cache->Snapshot();
  const auto before_fixed =
      engine.cache->FixedStateSnapshot();
  ASSERT_EQ(before_cache.requests.size(), 1u);
  ASSERT_TRUE(before_fixed.has_value());
  EXPECT_EQ(before_fixed->committed_slots, 1u);

  request->RewindToStartOfTurn(1);

  const auto released_cache = engine.cache->Snapshot();
  const auto released_fixed =
      engine.cache->FixedStateSnapshot();
  EXPECT_TRUE(released_cache.requests.empty());
  EXPECT_EQ(released_cache.free_blocks,
            released_cache.total_blocks);
  ASSERT_TRUE(released_fixed.has_value());
  EXPECT_EQ(released_fixed->committed_slots, 0u);
  EXPECT_EQ(released_fixed->free_slots,
            released_fixed->capacity);
  EXPECT_EQ(request->CurrentSequenceLength(), 0);
  EXPECT_EQ(request->ProcessedSequenceLength(), 0);
  EXPECT_EQ(request->CurrentTurnId(), 1u);
  EXPECT_FALSE(engine.engine->HasPendingRequests());

  engine.executor->SetForcedToken(6);
  const std::array<int32_t, 1> continuation{8};
  EXPECT_EQ(
      request->BeginTurn(
          continuation, std::optional<size_t>{1}),
      2u);
  EngineEvent continued;
  while (engine.engine->HasPendingRequests() &&
         continued.flags == EngineEventFlagNone) {
    continued = RunOne(*engine.engine);
  }
  ASSERT_EQ(continued.request, request);
  EXPECT_EQ(continued.token, 6);
  EXPECT_NE(continued.flags & EngineEventFlagTurnFinished,
            0u);
  EXPECT_EQ(request->CurrentSequenceLength(), 2);
  EXPECT_EQ(request->ProcessedSequenceLength(), 1);

  const auto rebuilt_cache = engine.cache->Snapshot();
  const auto rebuilt_fixed =
      engine.cache->FixedStateSnapshot();
  ASSERT_EQ(rebuilt_cache.requests.size(), 1u);
  EXPECT_EQ(rebuilt_cache.requests[0].request_id,
            request.get());
  EXPECT_EQ(rebuilt_cache.requests[0].used_slots, 1u);
  ASSERT_TRUE(rebuilt_fixed.has_value());
  EXPECT_EQ(rebuilt_fixed->committed_slots, 1u);
  const auto& rebuilt_slot =
      FixedSlotFor(*rebuilt_fixed, request.get());
  EXPECT_EQ(rebuilt_slot.committed_tokens, 1u);
}

TEST_F(EngineRunTest, DensePagedModelHasNoFixedStateReservation) {
  model_ = LoadSyntheticPagedModel();
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    EXPECT_FALSE(context.plan->fixed_state.required);
    EXPECT_EQ(context.plan->fixed_state.row_count, 0u);
    EXPECT_EQ(context.plan->fixed_state.new_slot_count, 0u);
    EXPECT_EQ(context.plan->fixed_state.staging_bytes, 0u);
    EXPECT_TRUE(context.fixed_state_slots.empty());
    EXPECT_TRUE(context.fixed_state_bindings.empty());
    EXPECT_EQ(context.fixed_state_staging_bytes, 0u);
  });

  EXPECT_EQ(RunOne(*engine.engine).request, request);
  EXPECT_FALSE(engine.cache->FixedStateSnapshot().has_value());
}

TEST_F(EngineRunTest, DensePagedPrefixCacheSkipsCommittedFullBlocks) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  auto cold = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, cold);
  ASSERT_TRUE(cold->IsTurnComplete());
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 1u);
  EXPECT_EQ(engine.executor->decoded_token_counts[0], prompt.size());
  cold->Close();

  auto warm = CreateRequestWithPrompt(engine.engine, prompt);
  size_t observed_adopted_prefix = 0;
  int64_t observed_processed_length = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    ASSERT_EQ(context.plan->requests.size(), 1u);
    ASSERT_NE(context.plan->requests[0].prefix_match, nullptr);
    EXPECT_EQ(context.plan->requests[0].prefix_match->token_count, 8u);
    EXPECT_EQ(context.plan->requests[0].unprocessed_token_count, 1u);
    EXPECT_EQ(context.plan->requests[0].logits_row_index, 0u);
    observed_adopted_prefix = warm->AdoptedPrefixLength();
    observed_processed_length = warm->ProcessedSequenceLength();
  });
  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);

  ASSERT_TRUE(warm->IsTurnComplete());
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 8u);
  ASSERT_EQ(engine.executor->decoded_token_counts.size(), 2u);
  EXPECT_EQ(engine.executor->decoded_token_counts[1], 1u);
  EXPECT_EQ(observed_adopted_prefix, 8u);
  EXPECT_EQ(observed_processed_length, 8);
  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->hits, 1u);
  EXPECT_EQ(metrics->matched_tokens, 8u);
  EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());

  engine.executor->SetExecutionCallback({});
  const std::array<int32_t, 1> continuation{11};
  warm->BeginTurn(continuation);
  EXPECT_EQ(warm->AdoptedPrefixLength(), 0u);
  const auto continuation_event = RunOne(*engine.engine);
  EXPECT_EQ(continuation_event.request, warm);
  EXPECT_EQ(continuation_event.usage.prompt_tokens, continuation.size());
  EXPECT_EQ(continuation_event.usage.cached_prompt_tokens, 0u);
}

TEST_F(EngineRunTest, RewindReleasesOnlyRequestReferencesToCachedPrefix) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  ASSERT_EQ(RunOne(*engine.engine).request, source);
  auto peer = CreateRequestWithPrompt(engine.engine, prompt);
  const auto peer_event = RunOne(*engine.engine);
  ASSERT_EQ(peer_event.request, peer);
  EXPECT_EQ(peer_event.usage.cached_prompt_tokens, 8u);

  const auto shared = engine.cache->Snapshot();
  ASSERT_EQ(shared.requests.size(), 2u);
  ASSERT_GE(shared.requests[0].block_ids.size(), 2u);
  const auto cached_ids = std::array{
      shared.requests[0].block_ids[0], shared.requests[0].block_ids[1]};
  for (const size_t id : cached_ids) {
    const auto block = std::find_if(
        shared.blocks.begin(), shared.blocks.end(),
        [id](const auto& entry) { return entry.block_id == id; });
    ASSERT_NE(block, shared.blocks.end());
    EXPECT_TRUE(block->indexed);
    EXPECT_EQ(block->ref_count, 3u);
  }
  EXPECT_TRUE(ValidateCacheInvariants(shared).empty());

  source->RewindToStartOfTurn(1);
  const auto one_owner = engine.cache->Snapshot();
  ASSERT_EQ(one_owner.requests.size(), 1u);
  EXPECT_EQ(one_owner.requests[0].request_id, peer.get());
  for (const size_t id : cached_ids) {
    const auto block = std::find_if(
        one_owner.blocks.begin(), one_owner.blocks.end(),
        [id](const auto& entry) { return entry.block_id == id; });
    ASSERT_NE(block, one_owner.blocks.end());
    EXPECT_EQ(block->ref_count, 2u);
  }
  EXPECT_TRUE(ValidateCacheInvariants(one_owner).empty());

  peer->RewindToStartOfTurn(1);
  const auto cache_only = engine.cache->Snapshot();
  EXPECT_TRUE(cache_only.requests.empty());
  EXPECT_EQ(cache_only.blocks.size(), cached_ids.size());
  for (const auto& block : cache_only.blocks) {
    EXPECT_TRUE(block.indexed);
    EXPECT_EQ(block.ref_count, 1u);
  }
  EXPECT_TRUE(ValidateCacheInvariants(cache_only).empty());

  ASSERT_EQ(source->BeginTurn(prompt, std::optional<size_t>{1}), 2u);
  const auto replay_event = RunOne(*engine.engine);
  EXPECT_EQ(replay_event.request, source);
  EXPECT_EQ(replay_event.usage.cached_prompt_tokens, 8u);
  EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
}

TEST_F(EngineRunTest, CanceledUnstartedPromptIsNotCountedAsCurrentTurnCache) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> canceled_prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  auto source = CreateRequestWithPrompt(engine.engine, canceled_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  source->Close();

  auto warm = CreateRequestWithPrompt(engine.engine, canceled_prompt);
  ASSERT_TRUE(warm->Cancel(warm->CurrentTurnId()));
  const auto canceled_event = RunOne(*engine.engine);
  EXPECT_EQ(canceled_event.request, warm);
  EXPECT_EQ(canceled_event.finish_reason, GenerationFinishReason::Canceled);
  const std::array<int32_t, 1> current_prompt{11};
  warm->BeginTurn(current_prompt);

  const auto event = RunOne(*engine.engine);
  EXPECT_EQ(event.request, warm);
  EXPECT_EQ(warm->AdoptedPrefixLength(), 8u);
  EXPECT_EQ(event.usage.prompt_tokens, current_prompt.size());
  EXPECT_EQ(event.usage.cached_prompt_tokens, 0u);
}

TEST_F(EngineRunTest, DensePagedPrefixAdoptionRollsBackAfterExecutionFailure) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  source->Close();
  const auto before = engine.cache->Snapshot();

  auto warm = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableBeforeExecution);
  const auto retryable = RunOne(*engine.engine);

  EXPECT_EQ(retryable.request, nullptr);
  EXPECT_EQ(retryable.error_code, EngineErrorCode::RetryableExecution);
  EXPECT_NE(retryable.flags & EngineEventFlagRetryable, 0u);
  EXPECT_EQ(warm->ProcessedSequenceLength(), 0);
  EXPECT_EQ(warm->AdoptedPrefixLength(), 0u);
  auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->hits, 0u);
  EXPECT_EQ(metrics->matched_tokens, 0u);
  const auto after = engine.cache->Snapshot();
  EXPECT_TRUE(ValidateCacheInvariants(after).empty());
  EXPECT_EQ(after.free_blocks, before.free_blocks);
  ASSERT_EQ(after.blocks.size(), before.blocks.size());
  for (size_t index = 0; index < after.blocks.size(); ++index) {
    EXPECT_EQ(after.blocks[index].block_id, before.blocks[index].block_id);
    EXPECT_EQ(after.blocks[index].ref_count, before.blocks[index].ref_count);
    EXPECT_EQ(after.blocks[index].indexed, before.blocks[index].indexed);
  }

  size_t observed_adopted_prefix = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext&) {
    observed_adopted_prefix = warm->AdoptedPrefixLength();
  });
  EXPECT_EQ(RunOne(*engine.engine).request, warm);
  EXPECT_EQ(observed_adopted_prefix, 8u);
  EXPECT_TRUE(warm->IsTurnComplete());
  metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->hits, 1u);
  EXPECT_EQ(metrics->matched_tokens, 8u);
}

TEST_F(EngineRunTest, DeferredPrefixMatchesAreSeparateFromCommittedAdoptions) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.max_batch_size = 1;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 5> cached_prompt{2, 3, 4, 5, 6};

  auto source = CreateRequestWithPrompt(engine.engine, cached_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  source->Close();

  const int32_t eos = EosToken(*model_);
  engine.executor->SetForcedToken(eos == 5 ? 6 : 5);
  TurnOptions blocker_options;
  blocker_options.max_generated_tokens = 3;
  const std::array<int32_t, 3> blocker_prompt{9, 10, 11};
  auto blocker = CreateRequestWithPrompt(
      engine.engine, blocker_prompt, blocker_options);
  EXPECT_EQ(RunOne(*engine.engine).request, blocker);

  auto warm = CreateRequestWithPrompt(engine.engine, cached_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, blocker);
  EXPECT_EQ(RunOne(*engine.engine).request, blocker);
  ASSERT_TRUE(blocker->IsTurnComplete());
  blocker->Close();

  engine.executor->SetForcedToken(eos);
  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 4u);

  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_GE(metrics->deferred_matches, 2u);
  EXPECT_EQ(metrics->matches, metrics->deferred_matches + 1);
  EXPECT_EQ(metrics->hits, 1u);
}

TEST_F(EngineRunTest, DuplicatePrefixStopsSealingItsSuffix) {
  model_ = LoadSyntheticPagedModel();
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.max_batch_size = 2;
  batching.max_scheduled_tokens = 8;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  auto first = CreateRequestWithPrompt(engine.engine, prompt);
  auto duplicate = CreateRequestWithPrompt(engine.engine, prompt);

  for (size_t iteration = 0;
       iteration < 8 &&
       (!first->IsTurnComplete() || !duplicate->IsTurnComplete());
       ++iteration) {
    RunOne(*engine.engine);
  }

  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->registered_blocks, 2u);
  EXPECT_EQ(metrics->duplicate_registrations, 1u);
  EXPECT_TRUE(first->IsTurnComplete());
  EXPECT_TRUE(duplicate->IsTurnComplete());
}

TEST_F(EngineRunTest, HybridPrefixCacheRestoresPagedAndFixedStateAtOneBoundary) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};

  size_t cold_step = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ++cold_step;
    ASSERT_EQ(context.plan->requests.size(), 1u);
    EXPECT_LE(context.plan->requests[0].unprocessed_token_count, 4u);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(
          binding, 0, cold_step == 1 ? 0.0f : static_cast<float>(cold_step - 1));
      FillFixedOutputRow(binding, 0, static_cast<float>(cold_step));
    }
  });
  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 4);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 8);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  ASSERT_TRUE(source->IsTurnComplete());
  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  // The checkpoint pool is bounded independently from paged retention. With one slot, capturing
  // the 8-token boundary evicts the older 4-token fixed-state payload while retaining the deeper
  // safe boundary.
  EXPECT_EQ(fixed->checkpoint_count, 1u);
  source->Close();

  auto warm = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.plan->requests.size(), 1u);
    const auto& entry = context.plan->requests.front();
    ASSERT_NE(entry.prefix_match, nullptr);
    ASSERT_NE(entry.prefix_match->fixed_state_checkpoint, nullptr);
    EXPECT_EQ(entry.prefix_match->token_count, 8u);
    EXPECT_EQ(entry.prefix_match->blocks.size(), 2u);
    EXPECT_EQ(entry.unprocessed_token_count, 1u);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 2.0f);
      FillFixedOutputRow(binding, 0, 3.0f);
    }
  });

  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 8u);
  EXPECT_EQ(warm->ProcessedSequenceLength(), 9);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, warm.get()).committed_tokens, 9u);
}

TEST_F(EngineRunTest, HybridBlockAlignedPromptRetainsLastAdoptableCheckpoint) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 12> prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};

  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 4);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 8);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  ASSERT_TRUE(source->IsTurnComplete());
  source->Close();

  auto warm = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.plan->requests.size(), 1u);
    const auto& entry = context.plan->requests.front();
    ASSERT_NE(entry.prefix_match, nullptr);
    ASSERT_NE(entry.prefix_match->fixed_state_checkpoint, nullptr);
    EXPECT_EQ(entry.prefix_match->token_count, 8u);
    EXPECT_EQ(entry.prefix_match->blocks.size(), 2u);
    EXPECT_EQ(entry.unprocessed_token_count, 4u);
  });

  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 8u);
  EXPECT_EQ(warm->ProcessedSequenceLength(), 12);
}

TEST_F(EngineRunTest, HybridShortPrefixDoesNotStrandLongerCheckpoint) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/8);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 32;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 23> prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
      14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    ASSERT_EQ(context.plan->requests.size(), 1u);
    const auto& entry = context.plan->requests.front();
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, static_cast<float>(entry.target_cache_slots - entry.unprocessed_token_count));
      FillFixedOutputRow(binding, 0, static_cast<float>(entry.target_cache_slots));
    }
  });
  const auto finish = [&](const std::shared_ptr<Request>& request) {
    EngineEvent event;
    for (size_t step = 0; step < 8 && !request->IsTurnComplete(); ++step) {
      event = RunOne(*engine.engine);
    }
    EXPECT_TRUE(request->IsTurnComplete());
    EXPECT_EQ(event.request, request);
    EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
    return event;
  };

  auto short_request = CreateRequestWithPrompt(
      engine.engine, std::span<const int32_t>{prompt}.first(15));
  EXPECT_EQ(finish(short_request).usage.cached_prompt_tokens, 0u);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 2u);
  short_request->Close();

  auto long_request = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(finish(long_request).usage.cached_prompt_tokens, 8u);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 4u);
  long_request->Close();

  auto repeat = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(finish(repeat).usage.cached_prompt_tokens, 16u);
  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->duplicate_registrations, 0u);
  EXPECT_EQ(metrics->hash_collisions, 0u);
  EXPECT_EQ(metrics->retention_refusals, 0u);
}

TEST_F(EngineRunTest, HybridPrefixRebuildsAfterUnrelatedRequestEvictsItsLastCheckpoint) {
  for (const bool fail_capture : {false, true}) {
    SCOPED_TRACE(fail_capture);
    model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
    auto& batching = *model_->config_->engine.dynamic_batching;
    batching.block_size = 4;
    batching.max_batch_size = 1;
    batching.num_blocks = 16;
    batching.prefix_caching = true;
    ScopedFailingCheckpointDevice device{*model_};
    auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
    const std::array<int32_t, 9> prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::array<int32_t, 5> unrelated_prompt{20, 21, 22, 23, 24};
    engine.executor->SetExecutionCallback([](ExecutionContext& context) {
      ASSERT_EQ(context.plan->requests.size(), 1u);
      const auto& entry = context.plan->requests.front();
      for (const auto& binding : context.fixed_state_bindings) {
        ExpectFixedInputRow(
            binding, 0, static_cast<float>(entry.target_cache_slots - entry.unprocessed_token_count));
        FillFixedOutputRow(binding, 0, static_cast<float>(entry.target_cache_slots));
      }
    });
    const auto finish = [&](const std::shared_ptr<Request>& request) {
      EngineEvent event;
      for (size_t step = 0; step < 4 && !request->IsTurnComplete(); ++step) {
        event = RunOne(*engine.engine);
      }
      EXPECT_TRUE(request->IsTurnComplete());
      EXPECT_EQ(event.request, request);
      EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
      EXPECT_EQ(engine.cache->FixedStateSnapshot()->checkpoint_count, 1u);
      return event;
    };

    auto first = CreateRequestWithPrompt(
        engine.engine, std::span<const int32_t>{prompt}.first(5));
    EXPECT_EQ(finish(first).usage.cached_prompt_tokens, 0u);
    first->Close();

    auto unrelated = CreateRequestWithPrompt(engine.engine, unrelated_prompt);
    EXPECT_EQ(finish(unrelated).usage.cached_prompt_tokens, 0u);
    EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 2u);
    EXPECT_EQ(engine.engine->PrefixCacheStats()->evictions, 0u);
    unrelated->Close();

    auto rebuild = CreateRequestWithPrompt(engine.engine, prompt);
    engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
      ASSERT_EQ(context.plan->requests.size(), 1u);
      const auto& entry = context.plan->requests.front();
      if (entry.target_cache_slots == 4) {
        EXPECT_TRUE(!entry.prefix_match || entry.prefix_match->Empty());
        if (fail_capture) {
          device.FailNextWrapWhen([rebuild] {
            return rebuild->ProcessedSequenceLength() == 4;
          });
        }
      }
      for (const auto& binding : context.fixed_state_bindings) {
        ExpectFixedInputRow(
            binding, 0, static_cast<float>(entry.target_cache_slots - entry.unprocessed_token_count));
        FillFixedOutputRow(binding, 0, static_cast<float>(entry.target_cache_slots));
      }
    });
    EXPECT_EQ(finish(rebuild).usage.cached_prompt_tokens, 0u);
    EXPECT_EQ(device.FailureCount(), fail_capture ? 1u : 0u);
    EXPECT_EQ(engine.engine->PrefixCacheStats()->publication_refusals, fail_capture ? 1u : 0u);
    rebuild->Close();

    auto repeat = CreateRequestWithPrompt(engine.engine, prompt);
    engine.executor->SetExecutionCallback([](ExecutionContext& context) {
      ASSERT_EQ(context.plan->requests.size(), 1u);
      const auto& entry = context.plan->requests.front();
      ASSERT_NE(entry.prefix_match, nullptr);
      ASSERT_NE(entry.prefix_match->fixed_state_checkpoint, nullptr);
      EXPECT_EQ(entry.prefix_match->token_count, 8u);
      EXPECT_EQ(entry.prefix_match->blocks.size(), 2u);
      EXPECT_EQ(entry.unprocessed_token_count, 1u);
      for (const auto& binding : context.fixed_state_bindings) {
        ExpectFixedInputRow(binding, 0, 8.0f);
        FillFixedOutputRow(binding, 0, 9.0f);
      }
    });
    EXPECT_EQ(finish(repeat).usage.cached_prompt_tokens, 8u);
    EXPECT_EQ(engine.engine->PrefixCacheStats()->duplicate_registrations, 0u);
    EXPECT_EQ(engine.engine->PrefixCacheStats()->hash_collisions, 0u);
    repeat->Close();
  }
}

TEST_F(EngineRunTest, HybridBranchBetweenCheckpointsPublishesItsLongerSuffix) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/8);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 2;
  batching.num_blocks = 32;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 25> prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
  std::vector<int32_t> seed(prompt.begin(), prompt.begin() + 17);
  seed[15] = 30;
  seed[16] = 29;
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    const auto& entry = context.plan->requests.front();
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, static_cast<float>(entry.target_cache_slots - entry.unprocessed_token_count));
      FillFixedOutputRow(binding, 0, static_cast<float>(entry.target_cache_slots));
    }
  });
  const auto finish = [&](std::span<const int32_t> tokens, size_t expected_cached) {
    auto request = CreateRequestWithPrompt(engine.engine, tokens);
    EngineEvent event;
    for (size_t step = 0; step < 8 && !request->IsTurnComplete(); ++step) {
      event = RunOne(*engine.engine);
    }
    EXPECT_TRUE(request->IsTurnComplete());
    EXPECT_EQ(event.request, request);
    EXPECT_EQ(event.usage.cached_prompt_tokens, expected_cached);
    EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
    request->Close();
  };
  finish(seed, 0);
  finish(seed, 16);
  finish(prompt, 8);
  finish(prompt, 24);
  // Both physical histories and their fixed-state endpoints now fit in the bounded budgets.
  // Alternating branches must preserve each warm endpoint instead of replacing the other branch.
  finish(seed, 16);
  finish(seed, 16);
  finish(prompt, 24);
  finish(prompt, 24);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->duplicate_registrations, 0u);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->hash_collisions, 0u);
}

TEST_F(EngineRunTest, ConcurrentHybridDuplicateCheckpointRetriesPrivateDivergentSuffix) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/8);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 2;
  batching.num_blocks = 32;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 17> first_prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second_prompt = first_prompt;
  second_prompt[14] = 30;

  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.plan->requests.size(); ++row) {
      const auto& entry = context.plan->requests[row];
      const auto committed_before =
          entry.target_cache_slots - entry.unprocessed_token_count;
      for (const auto& binding : context.fixed_state_bindings) {
        ExpectFixedInputRow(binding, row, static_cast<float>(committed_before));
        FillFixedOutputRow(binding, row, static_cast<float>(entry.target_cache_slots));
      }
    }
  });

  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);
  std::array<EngineEvent, 8> events;
  for (size_t step = 0;
       step < 8 && (!first->IsTurnComplete() || !second->IsTurnComplete()); ++step) {
    engine.engine->Run(events);
  }
  ASSERT_TRUE(first->IsTurnComplete());
  ASSERT_TRUE(second->IsTurnComplete());
  ASSERT_EQ(engine.engine->PrefixCacheStats()->duplicate_registrations, 1u);
  first->Close();
  second->Close();

  const auto finish_repeat = [&](std::span<const int32_t> prompt) {
    auto request = CreateRequestWithPrompt(engine.engine, prompt);
    EngineEvent event;
    for (size_t step = 0; step < 4 && !request->IsTurnComplete(); ++step) {
      event = RunOne(*engine.engine);
    }
    EXPECT_TRUE(request->IsTurnComplete());
    EXPECT_EQ(event.request, request);
    EXPECT_EQ(event.usage.cached_prompt_tokens, 16u);
    EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
    request->Close();
  };
  finish_repeat(first_prompt);
  finish_repeat(second_prompt);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->hash_collisions, 0u);
}

TEST_F(EngineRunTest, FailedHybridReplacementPreservesOldHitAndAllowsRetry) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  ScopedFailingCheckpointDevice device{*model_};
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 5> first_prompt{2, 3, 4, 5, 6};
  const std::array<int32_t, 5> second_prompt{20, 21, 22, 23, 24};
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, 7.0f);
    }
  });
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  ASSERT_EQ(RunOne(*engine.engine).request, first);
  first->Close();
  ASSERT_EQ(engine.cache->FixedStateSnapshot()->checkpoint_count, 1u);

  // Arm the failure after B's execution bindings have finished using the device. Hybrid prefix
  // metadata is now staged without publishing registered blocks, so a registered-block count is
  // not a valid capture seam. Preparation may still create wrappers after execution, so wait for
  // the request's committed cursor to reach the checkpoint boundary. The first matching wrapper
  // is checkpoint capture, before either the old endpoint or staged replacement is published.
  auto failed = CreateRequestWithPrompt(engine.engine, second_prompt);
  engine.executor->SetExecutionCallback([&device, failed](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, 9.0f);
    }
    device.FailNextWrapWhen([failed] {
      return failed->ProcessedSequenceLength() == 4;
    });
  });
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(device.FailureCount(), 1u);
  EXPECT_EQ(failed->ProcessedSequenceLength(), 4);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->publication_refusals, 1u);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 1u);
  EXPECT_EQ(engine.cache->FixedStateSnapshot()->checkpoint_count, 1u);
  ASSERT_EQ(RunOne(*engine.engine).request, failed);
  failed->Close();

  auto first_repeat = CreateRequestWithPrompt(engine.engine, first_prompt);
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 7.0f);
      FillFixedOutputRow(binding, 0, 7.0f);
    }
  });
  const auto first_event = RunOne(*engine.engine);
  ASSERT_EQ(first_event.request, first_repeat);
  EXPECT_EQ(first_event.usage.cached_prompt_tokens, 4u);
  first_repeat->Close();

  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, 9.0f);
    }
  });
  auto retry = CreateRequestWithPrompt(engine.engine, second_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  ASSERT_EQ(RunOne(*engine.engine).request, retry);
  retry->Close();

  auto second_repeat = CreateRequestWithPrompt(engine.engine, second_prompt);
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 9.0f);
      FillFixedOutputRow(binding, 0, 9.0f);
    }
  });
  const auto second_event = RunOne(*engine.engine);
  ASSERT_EQ(second_event.request, second_repeat);
  EXPECT_EQ(second_event.usage.cached_prompt_tokens, 4u);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->publication_refusals, 1u);
  EXPECT_EQ(device.FailureCount(), 1u);
  EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
}

TEST_F(EngineRunTest, HybridPartialChunksStayPrivateUntilCheckpointBoundary) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/6);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 19> prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
      14, 15, 16, 17, 18, 19, 20};
  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 6);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 0u);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 12);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 3u);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 18);
  EXPECT_EQ(engine.engine->PrefixCacheStats()->registered_blocks, 3u);
  ASSERT_EQ(RunOne(*engine.engine).request, source);
  source->Close();

  auto repeat = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  const auto event = RunOne(*engine.engine);
  EXPECT_EQ(event.request, repeat);
  EXPECT_EQ(event.usage.cached_prompt_tokens, 12u);
  EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
}

TEST_F(EngineRunTest, ConcurrentHybridShortAndLongRequestsAllowLaterExtension) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/8);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 2;
  batching.num_blocks = 32;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 23> prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
      14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  auto short_request = CreateRequestWithPrompt(
      engine.engine, std::span<const int32_t>{prompt}.first(15));
  auto long_request = CreateRequestWithPrompt(engine.engine, prompt);
  std::array<EngineEvent, 8> events;
  for (size_t step = 0; step < 8 && engine.engine->HasPendingRequests(); ++step) {
    engine.engine->Run(events);
  }
  ASSERT_TRUE(short_request->IsTurnComplete());
  ASSERT_TRUE(long_request->IsTurnComplete());
  ASSERT_EQ(engine.engine->PrefixCacheStats()->duplicate_registrations, 1u);
  short_request->Close();
  long_request->Close();

  // The long request's duplicate checkpoint at 8 stayed retryable, so it published its private
  // extension at 16 during the concurrent run rather than waiting for a later replay.
  for (const size_t expected_cached : {16u, 16u}) {
    auto repeat = CreateRequestWithPrompt(engine.engine, prompt);
    EngineEvent event;
    for (size_t step = 0; step < 8 && !repeat->IsTurnComplete(); ++step) {
      event = RunOne(*engine.engine);
    }
    ASSERT_TRUE(repeat->IsTurnComplete());
    EXPECT_EQ(event.request, repeat);
    EXPECT_EQ(event.usage.cached_prompt_tokens, expected_cached);
    EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());
    repeat->Close();
  }
}

TEST_F(EngineRunTest, HybridPrefixCacheResumesPartwayThroughConfiguredChunk) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/8);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.max_scheduled_tokens = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));

  size_t state_value = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ++state_value;
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, static_cast<float>(state_value));
    }
  });

  const std::array<int32_t, 5> source_prompt{2, 3, 4, 5, 6};
  auto source = CreateRequestWithPrompt(engine.engine, source_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(source->ProcessedSequenceLength(), 4);

  // Finish the source without the temporary global cap. Its first full block retains the
  // checkpoint captured at token 4.
  batching.max_scheduled_tokens = 8;
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  ASSERT_TRUE(source->IsTurnComplete());
  source->Close();

  const std::array<int32_t, 13> warm_prompt{
      2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
  auto warm = CreateRequestWithPrompt(engine.engine, warm_prompt);
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.plan->requests.size(), 1u);
    const auto& entry = context.plan->requests.front();
    ASSERT_NE(entry.prefix_match, nullptr);
    ASSERT_NE(entry.prefix_match->fixed_state_checkpoint, nullptr);
    EXPECT_EQ(entry.prefix_match->token_count, 4u);
    EXPECT_EQ(entry.unprocessed_token_count, 8u);
    EXPECT_EQ(warm->ProcessedSequenceLength(), 4);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 1.0f);
      FillFixedOutputRow(binding, 0, 3.0f);
    }
  });

  // The 8-token chunk starts at the adopted position 4, rather than being reduced to one block.
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(warm->ProcessedSequenceLength(), 12);
}

TEST_F(EngineRunTest, HybridPrefixAdoptionRecyclesSingleCheckpointSlotInSameStep) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.max_batch_size = 1;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));

  const std::array<int32_t, 5> first_prompt{2, 3, 4, 5, 6};
  auto first = CreateRequestWithPrompt(engine.engine, first_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(RunOne(*engine.engine).request, first);
  first->Close();

  const std::array<int32_t, 9> second_prompt{2, 3, 4, 5, 7, 8, 9, 10, 11};
  auto second = CreateRequestWithPrompt(engine.engine, second_prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(second->ProcessedSequenceLength(), 8);
  EXPECT_EQ(RunOne(*engine.engine).request, second);
  second->Close();

  auto third = CreateRequestWithPrompt(engine.engine, second_prompt);
  size_t adopted_tokens = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan->requests[0].prefix_match, nullptr);
    adopted_tokens = context.plan->requests[0].prefix_match->token_count;
  });
  EXPECT_EQ(RunOne(*engine.engine).request, third);
  EXPECT_EQ(adopted_tokens, 8u);
}

TEST_F(EngineRunTest, HybridPrefixAdoptionRollbackKeepsCheckpointReusable) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};

  size_t source_step = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ++source_step;
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, static_cast<float>(source_step));
    }
  });
  auto source = CreateRequestWithPrompt(engine.engine, prompt);
  EXPECT_EQ(RunOne(*engine.engine).request, nullptr);
  EXPECT_EQ(RunOne(*engine.engine).request, source);
  source->Close();
  const auto before = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(before.has_value());
  EXPECT_EQ(before->checkpoint_count, 1u);

  auto warm = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableBeforeExecution);
  const auto retryable = RunOne(*engine.engine);
  EXPECT_EQ(retryable.request, nullptr);
  EXPECT_NE(retryable.flags & EngineEventFlagRetryable, 0u);
  EXPECT_EQ(warm->ProcessedSequenceLength(), 0);
  auto after = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(after.has_value());
  EXPECT_EQ(after->checkpoint_count, 1u);
  EXPECT_EQ(after->committed_slots, 0u);

  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan->requests[0].prefix_match, nullptr);
    EXPECT_EQ(context.plan->requests[0].prefix_match->token_count, 4u);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 1.0f);
      FillFixedOutputRow(binding, 0, 2.0f);
    }
  });
  const auto warm_event = RunOne(*engine.engine);
  EXPECT_EQ(warm_event.request, warm);
  EXPECT_EQ(warm_event.usage.cached_prompt_tokens, 4u);
}

TEST_F(EngineRunTest, HybridPrefixCacheDoesNotSealGeneratedBlocksWithoutCheckpoints) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/4);
  auto& batching = *model_->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 16;
  batching.prefix_caching = true;
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  engine.executor->SetForcedToken(11);
  const std::array<int32_t, 5> prompt{2, 3, 4, 5, 6};
  TurnOptions options;
  options.max_generated_tokens = 6;
  auto request = CreateRequestWithPrompt(engine.engine, prompt, options);

  for (size_t iteration = 0;
       iteration < 8 && request->TurnGeneratedTokens() < 4;
       ++iteration) {
    RunOne(*engine.engine);
  }

  ASSERT_EQ(request->TurnGeneratedTokens(), 4u);
  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->registered_blocks, 1u);
  const auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->checkpoint_count, 1u);

  engine.executor->SetForcedToken(EosToken(*model_));
  EXPECT_EQ(RunOne(*engine.engine).request, request);
}

TEST_F(EngineRunTest, CompositeMixedPrefillDefersResidentDraft) {
  model_ = LoadSyntheticCompositeModel();
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 3;
  const int32_t eos = EosToken(*model_);
  auto engine = MakeCompositeDoublesEngine(
      model_, eos == 5 ? 6 : 5);
  auto decode = CreateRequestWithPrompt(engine.engine, Prompt(10));

  ASSERT_EQ(RunOne(*engine.engine).request, decode);
  const auto decode_before_mixed = decode->Snapshot();
  decode->SetDraftTokens(std::array<int32_t, 1>{11});
  const std::array<int32_t, 5> long_prompt{2, 3, 4, 5, 6};
  auto prefill = CreateRequestWithPrompt(
      engine.engine, long_prompt);

  // The deferred draft's token goes to the prefill instead of going unused.
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    ASSERT_EQ(context.plan->requests.size(), 2u);
    EXPECT_EQ(context.plan->token_count, 3u);
    const auto& decode_entry = context.plan->requests[0];
    EXPECT_EQ(decode_entry.request_id, decode.get());
    EXPECT_EQ(decode_entry.unprocessed_token_count, 1u);
    EXPECT_EQ(decode_entry.draft_token_count, 0u);
    EXPECT_EQ(decode_entry.whole_sequence_cache_slots,
              static_cast<size_t>(decode->CurrentSequenceLength()));
    const auto& prefill_entry = context.plan->requests[1];
    EXPECT_EQ(prefill_entry.request_id, prefill.get());
    EXPECT_EQ(prefill_entry.unprocessed_token_count, 2u);
    for (const auto& binding : context.fixed_state_bindings) {
      for (size_t row = 0; row < context.plan->requests.size(); ++row) {
        FillFixedOutputRow(binding, row, static_cast<float>(row + 1));
      }
    }
  });

  EXPECT_EQ(RunOne(*engine.engine).request, decode);
  EXPECT_EQ(decode->ProcessedSequenceLength(),
            decode_before_mixed.processed_sequence_length + 1);
  EXPECT_EQ(prefill->ProcessedSequenceLength(), 2);
  EXPECT_TRUE(prefill->IsPrefill());
}

TEST_F(EngineRunTest, CompositeReservationExposesRowsAndCommitsBothStates) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));

  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_NE(context.plan, nullptr);
    ASSERT_TRUE(context.plan->fixed_state.required);
    EXPECT_EQ(context.plan->fixed_state.row_count, 2u);
    EXPECT_EQ(context.plan->fixed_state.new_slot_count, 2u);
    EXPECT_GT(context.fixed_state_staging_bytes, 0u);
    EXPECT_EQ(context.fixed_state_staging_bytes,
              context.plan->fixed_state.staging_bytes);
    ASSERT_EQ(context.fixed_state_slots.size(), 2u);
    // conv layers [0, 3] plus recurrent layers [2, 5] => four fixed tensors.
    ASSERT_EQ(context.fixed_state_bindings.size(), 4u);
    for (size_t row = 0; row < context.plan->requests.size(); ++row) {
      EXPECT_EQ(context.fixed_state_slots[row].request_id,
                context.plan->requests[row].request_id);
      for (const auto& binding : context.fixed_state_bindings) {
        ExpectFixedInputRow(binding, row, 0.0f);
        FillFixedOutputRow(binding, row, row == 0 ? 11.0f : 22.0f);
      }
    }
    const auto fixed = engine.cache->FixedStateSnapshot();
    ASSERT_TRUE(fixed.has_value());
    EXPECT_TRUE(ValidateCompositeStateInvariants(
                    engine.cache->Snapshot(context.cache_reservation), *fixed,
                    {first->Snapshot(), second->Snapshot()})
                    .empty());
  });

  EXPECT_EQ(RunOne(*engine.engine).request, first);
  const auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 2u);
  EXPECT_EQ(fixed->reserved_slots, 0u);
  EXPECT_EQ(fixed->free_slots, fixed->capacity - 2);
  EXPECT_EQ(FixedSlotFor(*fixed, first.get()).state_generation, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, first.get()).committed_tokens, 3u);
  EXPECT_EQ(FixedSlotFor(*fixed, second.get()).state_generation, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, second.get()).committed_tokens, 3u);
  EXPECT_TRUE(ValidateCompositeStateInvariants(
                  engine.cache->Snapshot(), *fixed,
                  {first->Snapshot(), second->Snapshot()})
                  .empty());
}

TEST_F(EngineRunTest, CompositeExecutionFailureDiscardsBothAndRetryMatches) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  int callback_calls = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ++callback_calls;
    ASSERT_EQ(context.fixed_state_slots.size(), 1u);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 0.0f);
      FillFixedOutputRow(binding, 0, 7.0f);
    }
  });
  engine.executor->SetNextFailure(
      ScriptedExecutionFailure::RetryableDuringExecution);

  const auto retryable = RunOne(*engine.engine);
  EXPECT_EQ(retryable.flags, EngineEventFlagRetryable);
  EXPECT_EQ(retryable.error_code, EngineErrorCode::RetryableExecution);

  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 0u);
  EXPECT_EQ(fixed->reserved_slots, 0u);
  EXPECT_EQ(fixed->free_slots, fixed->capacity);
  EXPECT_TRUE(engine.cache->Snapshot().requests.empty());
  EXPECT_EQ(request->Snapshot().processed_sequence_length, 0);

  EXPECT_EQ(RunOne(*engine.engine).request, request);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(callback_calls, 2);
  EXPECT_EQ(fixed->committed_slots, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 3u);
}

TEST_F(EngineRunTest, CompositePostProcessingFailurePreservesResidentState) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  float expected_input = 0.0f;
  float staged_output = 5.0f;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, expected_input);
      FillFixedOutputRow(binding, 0, staged_output);
    }
  });

  ASSERT_EQ(RunOne(*engine.engine).request, request);
  expected_input = 5.0f;
  staged_output = 99.0f;
  engine.executor->SetNextFailure(ScriptedExecutionFailure::PostProcessing);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 3u);
  ASSERT_EQ(engine.cache->Snapshot().requests.size(), 1u);
  EXPECT_EQ(engine.cache->Snapshot().requests[0].used_slots, 3u);

  staged_output = 6.0f;
  EXPECT_EQ(RunOne(*engine.engine).request, request);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 2u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 4u);
}

TEST_F(EngineRunTest, CompositeChunkFailureRetriesAndContinuesResidentState) {
  model_ = LoadSyntheticCompositeModelWithChunking(/*chunk_size=*/2);
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  const std::vector<int32_t> prompt{2, 3, 4, 5, 6};
  auto request = CreateRequestWithPrompt(engine.engine, prompt);

  size_t execution_count = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ++execution_count;
    const float expected_input =
        execution_count == 1
            ? 0.0f
        : execution_count <= 3
            ? 1.0f
            : static_cast<float>(execution_count - 1);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, expected_input);
      FillFixedOutputRow(binding, 0, static_cast<float>(execution_count));
    }
    if (execution_count == 1) {
      engine.executor->SetNextFailure(
          ScriptedExecutionFailure::RetryableDuringExecution);
    }
  });

  std::array<EngineEvent, 1> storage;
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_EQ(request->ProcessedSequenceLength(), 2);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);

  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(request->ProcessedSequenceLength(), 2);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 2u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 1u);
  ASSERT_EQ(engine.cache->Snapshot().requests.size(), 1u);
  EXPECT_EQ(engine.cache->Snapshot().requests[0].used_slots, 2u);

  EXPECT_EQ(engine.engine->Run(storage), 0u);
  EXPECT_EQ(request->ProcessedSequenceLength(), 4);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->ProcessedSequenceLength(), 5);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 5u);

  const std::vector<int32_t> continuation{7, 8, 9};
  request->BeginTurn(continuation);
  EXPECT_EQ(engine.engine->Run(storage), 0u);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  EXPECT_EQ(request->status_, RequestStatus::TurnComplete);
  EXPECT_EQ(request->ProcessedSequenceLength(), 8);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 8u);
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation,
            execution_count - 1);
}

TEST_F(EngineRunTest, CompositeReservationRequiredMismatchIsFatal) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  engine.cache->ScriptFixedStateMismatch(
      FixedStateResourcePlan{true, 1, 1, 256}, /*slots=*/{},
      /*staging_bytes=*/0);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, PlanningAllocationFailureDoesNotPoisonEngine) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.cache->ThrowPlanningBadAllocOnce();

  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), std::bad_alloc);
  EXPECT_EQ(request->status_, RequestStatus::Assigned);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_EQ(RunOne(*engine.engine).request, request);
}

TEST_F(EngineRunTest, PrefixPublicationAllocationFailureDoesNotPoisonEngine) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(
      model_, /*capacity=*/4, eos == 5 ? 6 : 5);
  TurnOptions options;
  options.max_generated_tokens = 2;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  engine.cache->ThrowSealBadAllocOnce();

  const auto committed = RunOne(*engine.engine);
  EXPECT_EQ(committed.request, request);
  EXPECT_NE(committed.flags & EngineEventFlagToken, 0u);
  const auto metrics = engine.engine->PrefixCacheStats();
  ASSERT_TRUE(metrics.has_value());
  EXPECT_EQ(metrics->publication_refusals, 1u);

  EXPECT_EQ(RunOne(*engine.engine).request, request);
}

TEST_F(EngineRunTest, PrefixPublicationInvariantFailurePoisonsEngine) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(
      model_, /*capacity=*/4, eos == 5 ? 6 : 5);
  TurnOptions options;
  options.max_generated_tokens = 2;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  engine.cache->ThrowSealInvariantFailureOnce();

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, PlanningConsistencyFailurePoisonsEngine) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.cache->ThrowPlanningConsistencyOnce();

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, OverselectedTokenBudgetPoisonsEngine) {
  model_->config_->engine.dynamic_batching->max_scheduled_tokens = 1;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(11));
  engine.cache->OverselectPlanningOnce();

  std::array<EngineEvent, 2> failures;
  ASSERT_EQ(engine.engine->Run(failures), failures.size());
  EXPECT_EQ(failures[0].request, first);
  EXPECT_EQ(failures[1].request, second);
  for (const auto& failure : failures) {
    EXPECT_EQ(failure.flags,
              EngineEventFlagTurnFinished | EngineEventFlagFailed);
    EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  }
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, CommitPreparationFailureRestoresRequestStateBeforeFatal) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, /*forced_token=*/7);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  const auto sequence_length = request->CurrentSequenceLength();
  engine.cache->ThrowPrepareFailureOnce();

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
  EXPECT_EQ(request->CurrentSequenceLength(), sequence_length);
  EXPECT_EQ(request->ProcessedSequenceLength(), 0);
  EXPECT_EQ(engine.cache->AllocatedCount(), 0u);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, PartialReplayPreparationFailureDoesNotPublishTokens) {
  const int32_t filler = EosToken(*model_) == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, filler);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const auto before = request->Snapshot();
  const auto generated = request->TurnGeneratedTokens();
  const auto commits = engine.cache->reservation_commit_calls;

  request->SetDraftTokens(std::vector<int32_t>{11, 12, 13});
  engine.executor->SetVerifyRowTokens({11, 12, 21, 22});
  engine.cache->ThrowPrepareFailureOnce();

  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 1u);
  EXPECT_EQ(events[0].request, request);
  EXPECT_EQ(events[0].flags, EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(events[0].error_code, EngineErrorCode::EngineContractFailure);
  ASSERT_EQ(engine.cache->prefix_commits.size(), 1u);
  EXPECT_EQ(engine.cache->prefix_commits[0].step_tokens, 4u);
  EXPECT_EQ(engine.cache->prefix_commits[0].kept_tokens, 3u);
  EXPECT_EQ(engine.cache->reservation_commit_calls, commits);
  EXPECT_EQ(request->CurrentSequenceLength(), before.current_sequence_length);
  EXPECT_EQ(request->ProcessedSequenceLength(), before.processed_sequence_length);
  EXPECT_EQ(request->TurnGeneratedTokens(), generated);
  EXPECT_THROW(static_cast<void>(RunOne(*engine.engine)), EngineStepError);
}

TEST_F(EngineRunTest, CompositeReservationOverreportedRowsAreFatal) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  static const char extra_request_storage{};
  engine.cache->ScriptFixedStateMismatch(
      FixedStateResourcePlan{true, 2, 1, 0},
      {
          FixedStateSlotHandle{nullptr, request.get(), 0, 0},
          FixedStateSlotHandle{nullptr, &extra_request_storage, 1, 0},
      },
      /*staging_bytes=*/0);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
}

TEST_F(EngineRunTest, CompositeReservationRowOrderMismatchIsFatal) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  static const char other_storage{};
  engine.cache->ScriptFixedStateMismatch(
      FixedStateResourcePlan{true, 1, 1, 0},
      {FixedStateSlotHandle{nullptr, &other_storage, 0, 0}},
      /*staging_bytes=*/0);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
}

TEST_F(EngineRunTest, CompositeReservationNewSlotCountMismatchIsFatal) {
  auto engine = MakeDoublesEngine(model_, /*capacity=*/4, EosToken(*model_));
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.cache->ScriptFixedStateMismatch(
      FixedStateResourcePlan{true, 1, 1, 0},
      {FixedStateSlotHandle{nullptr, request.get(), 0, 0}},
      /*staging_bytes=*/0,
      /*reservation_new_slot_count=*/0);

  const auto failure = RunOne(*engine.engine);
  EXPECT_EQ(failure.request, request);
  EXPECT_EQ(failure.flags,
            EngineEventFlagTurnFinished | EngineEventFlagFailed);
  EXPECT_EQ(failure.error_code, EngineErrorCode::EngineContractFailure);
}

TEST_F(EngineRunTest, CompositeCapacityBackpressureDefersNewAdmission) {
  model_ = LoadSyntheticCompositeModel();
  model_->config_->engine.dynamic_batching->max_batch_size = 2;
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 1.0f);
      }
    }
  });

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_EQ(RunOne(*engine.engine).request, second);
  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  ASSERT_EQ(fixed->capacity, 2u);
  EXPECT_EQ(fixed->committed_slots, 2u);
  EXPECT_EQ(fixed->free_slots, 0u);

  auto third = CreateRequestWithPrompt(engine.engine, Prompt(30));
  size_t observed_new_slots = 999;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    observed_new_slots = context.plan->fixed_state.new_slot_count;
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 2.0f);
      }
    }
  });
  ASSERT_EQ(RunOne(*engine.engine).request, first);
  EXPECT_EQ(observed_new_slots, 0u);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 2u);
  EXPECT_EQ(fixed->free_slots, 0u);
  EXPECT_FALSE(engine.cache->IsResident(third));
  EXPECT_EQ(third->status_, RequestStatus::Assigned);
}

TEST_F(EngineRunTest, CompositeRemovalReleasesBothAndIsolatesSibling) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 10.0f + static_cast<float>(row));
      }
    }
  });

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  ASSERT_EQ(fixed->committed_slots, 2u);
  const auto second_generation =
      FixedSlotFor(*fixed, second.get()).state_generation;

  first->Close();
  EXPECT_FALSE(engine.cache->IsResident(first));

  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 1u);
  EXPECT_EQ(fixed->free_slots, fixed->capacity - 1);
  EXPECT_EQ(FixedSlotFor(*fixed, second.get()).state_generation,
            second_generation);
  ASSERT_EQ(engine.cache->Snapshot().requests.size(), 1u);
  EXPECT_EQ(engine.cache->Snapshot().requests[0].request_id, second.get());
  EXPECT_TRUE(ValidateCompositeStateInvariants(
                  engine.cache->Snapshot(), *fixed, {second->Snapshot()})
                  .empty());
}

TEST_F(EngineRunTest, CompositeStagedOutputInvisibleUntilPublish) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  float committed_value = 0.0f;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, committed_value);
      FillFixedOutputRow(binding, 0, committed_value + 1.0f);
    }
    committed_value += 1.0f;
  });

  EXPECT_EQ(RunOne(*engine.engine).request, request);
  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 1u);
  EXPECT_EQ(RunOne(*engine.engine).request, request);
  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).state_generation, 2u);
}

TEST_F(EngineRunTest, CompositeAggregateAdmissionCommitsEveryNewTable) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  std::vector<std::shared_ptr<Request>> requests;
  for (int i = 0; i < 3; ++i) {
    requests.push_back(CreateRequestWithPrompt(
        engine.engine, Prompt(10 * (i + 1))));
  }
  size_t observed_rows = 0;
  size_t observed_new = 0;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    observed_rows = context.fixed_state_slots.size();
    observed_new = context.plan->fixed_state.new_slot_count;
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 1.0f);
      }
    }
  });

  EXPECT_EQ(RunOne(*engine.engine).request, requests[0]);
  EXPECT_EQ(observed_rows, 3u);
  EXPECT_EQ(observed_new, 3u);
  const auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 3u);
  std::vector<RequestStateSnapshot> snapshots;
  for (const auto& request : requests) {
    EXPECT_TRUE(engine.cache->IsResident(request));
    EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 3u);
    snapshots.push_back(request->Snapshot());
  }
  EXPECT_EQ(engine.cache->Snapshot().requests.size(), 3u);
  EXPECT_TRUE(
      ValidateCompositeStateInvariants(
          engine.cache->Snapshot(), *fixed, snapshots)
          .empty());
}

TEST_F(EngineRunTest, CompositeCompletionRemovalFreesSlotForReadmission) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, EosToken(*model_));
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      FillFixedOutputRow(binding, 0, 31.0f);
    }
  });

  ASSERT_EQ(RunOne(*engine.engine).request, first);
  ASSERT_TRUE(first->IsTurnComplete());
  const auto completed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(completed.has_value());
  const auto released_slot = FixedSlotFor(*completed, first.get()).slot;
  const auto first_generation =
      FixedSlotFor(*completed, first.get()).generation;

  first->Close();
  auto after_removal = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(after_removal.has_value());
  EXPECT_EQ(after_removal->committed_slots, 0u);

  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    ASSERT_EQ(context.fixed_state_slots.size(), 1u);
    EXPECT_EQ(context.fixed_state_slots[0].slot, released_slot);
    for (const auto& binding : context.fixed_state_bindings) {
      ExpectFixedInputRow(binding, 0, 0.0f);
      FillFixedOutputRow(binding, 0, 41.0f);
    }
  });

  EXPECT_EQ(RunOne(*engine.engine).request, second);
  const auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(fixed->committed_slots, 1u);
  EXPECT_EQ(FixedSlotFor(*fixed, second.get()).slot, released_slot);
  EXPECT_GT(FixedSlotFor(*fixed, second.get()).generation, first_generation);
  ASSERT_EQ(engine.cache->Snapshot().requests.size(), 1u);
  EXPECT_EQ(engine.cache->Snapshot().requests[0].request_id, second.get());
}

TEST_F(EngineRunTest, CompositeOrdersResidentRowsByFixedSlotButEventsBySchedulerRank) {
  model_ = LoadSyntheticCompositeModel();
  auto engine = MakeCompositeDoublesEngine(model_, /*forced_token=*/5);
  auto first = CreateRequestWithPrompt(engine.engine, Prompt(10));
  auto second = CreateRequestWithPrompt(engine.engine, Prompt(20));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 10.0f + static_cast<float>(row));
      }
    }
  });
  EXPECT_EQ(RunOne(*engine.engine).request, first);
  EXPECT_EQ(RunOne(*engine.engine).request, second);

  auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  ASSERT_EQ(FixedSlotFor(*fixed, first.get()).slot, 0u);
  ASSERT_EQ(FixedSlotFor(*fixed, second.get()).slot, 1u);
  first->Close();

  auto replacement =
      CreateRequestWithPrompt(engine.engine, Prompt(30));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 20.0f + static_cast<float>(row));
      }
    }
  });
  EXPECT_EQ(RunOne(*engine.engine).request, second);
  EXPECT_EQ(RunOne(*engine.engine).request, replacement);

  fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  ASSERT_EQ(FixedSlotFor(*fixed, replacement.get()).slot, 0u);
  ASSERT_EQ(FixedSlotFor(*fixed, second.get()).slot, 1u);

  engine.executor->SetExecutionCallback(
      [&](ExecutionContext& context) {
        ASSERT_EQ(context.plan->fixed_state.new_slot_count, 0u);
        ASSERT_EQ(context.plan->requests.size(), 2u);
        EXPECT_EQ(context.plan->requests[0].request_id, replacement.get());
        EXPECT_EQ(context.plan->requests[1].request_id, second.get());
        EXPECT_EQ(context.fixed_state_slots[0].slot, 0u);
        EXPECT_EQ(context.fixed_state_slots[1].slot, 1u);
        for (const auto& binding : context.fixed_state_bindings) {
          FillFixedOutputRow(binding, 0, 30.0f);
          FillFixedOutputRow(binding, 1, 31.0f);
        }
      });
  // Physical execution is fixed-slot ordered, but events retain the scheduler's decode order.
  EXPECT_EQ(RunOne(*engine.engine).request, second);
  EXPECT_EQ(RunOne(*engine.engine).request, replacement);
}

TEST_F(EngineRunTest, DraftTreeGreedyAcceptsNonContiguousPathAndMatchesSequentialReference) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  model_->config_->model.decoder.inputs.tree_parent_ids = "tree_parent_ids";
  ScopedEnvironmentVariable trace{"ORT_GENAI_TRACE_SPECULATIVE", "1"};

  // Sequential reference over the exact same deterministic target predictions {12, 14, 25}.
  auto ref_engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  auto ref_req = CreateRequestWithPrompt(ref_engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*ref_engine.engine).request, ref_req);
  const auto first_position = ref_req->CurrentSequenceLength();
  ::testing::internal::CaptureStdout();
  for (const int32_t next_tok : {12, 14, 25}) {
    ref_engine.executor->SetForcedToken(next_tok);
    const auto ev = RunOne(*ref_engine.engine);
    EXPECT_EQ(ev.request, ref_req);
    EXPECT_EQ(ev.token, next_tok);
  }
  const auto reference_trace = ::testing::internal::GetCapturedStdout();

  // Root 0 examines three siblings before accepting node 3 (tok=12). Node 3
  // accepts node 5 (tok=14), whose leaf emits bonus 25 without examining a proposal.
  auto tree_engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  tree_engine.cache->SetMaxDraftTokensPerStep(5);
  auto tree_req = CreateRequestWithPrompt(tree_engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*tree_engine.engine).request, tree_req);

  const std::array<int32_t, 5> drafts{11, 15, 12, 13, 14};
  const std::array<int32_t, 6> parents{-1, 0, 0, 0, 1, 3};
  const std::array<int32_t, 6> depths{0, 1, 1, 1, 2, 2};
  tree_req->SetDraftTree(drafts, parents, depths);
  ASSERT_TRUE(tree_req->HasDraftTree());
  tree_engine.executor->SetVerifyRowTokens({12, 30, 30, 14, 31, 25});

  std::array<EngineEvent, 4> events;
  ::testing::internal::CaptureStdout();
  size_t event_count{};
  EXPECT_NO_THROW(event_count = tree_engine.engine->Run(events));
  const auto tree_trace = ::testing::internal::GetCapturedStdout();
  ASSERT_EQ(event_count, 3u);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 14);
  EXPECT_EQ(events[2].token, 25);
  EXPECT_EQ(tree_req->CurrentSequenceLength(), ref_req->CurrentSequenceLength());
  EXPECT_EQ(tree_req->ProcessedSequenceLength(), ref_req->ProcessedSequenceLength());
  EXPECT_EQ(tree_req->TurnGeneratedTokens(), ref_req->TurnGeneratedTokens());
  EXPECT_FALSE(tree_req->HasDraftTree());
  ASSERT_EQ(tree_engine.cache->tree_commits.size(), 1u);
  EXPECT_EQ(tree_engine.cache->tree_commits[0].step_tokens, 6u);
  EXPECT_EQ(tree_engine.cache->tree_commits[0].accepted_nodes, (std::vector<int32_t>{0, 3, 5}));
  const auto stats = tree_engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 4u);
  const auto expected_row = [](int64_t position, int64_t past, int node, int token) {
    return "\"position\":" + std::to_string(position) + ",\"past\":" + std::to_string(past) +
           ",\"node\":" + std::to_string(node) + ",\"target\":" + std::to_string(token) + ",";
  };
  EXPECT_NE(reference_trace.find(expected_row(first_position + 2, first_position + 1, -1, 25)), std::string::npos);
  EXPECT_NE(tree_trace.find(expected_row(first_position + 2, first_position - 1, 5, 25)), std::string::npos);
}

TEST_F(EngineRunTest, ExplicitDraftTreeUsesCapacitySeparateFromLinearDrafts) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/16, filler);
  engine.cache->SetMaxDraftTokensPerStep(7);
  engine.cache->SetMaxDraftTreeTokensPerStep(8);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const std::array<int32_t, 8> drafts{11, 12, 13, 14, 15, 16, 17, 18};
  const std::array<int32_t, 9> parents{-1, 0, 1, 2, 3, 4, 5, 6, 7};
  const std::array<int32_t, 9> depths{0, 1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_THROW(request->SetDraftTokens(drafts), std::runtime_error);
  request->SetDraftTree(drafts, parents, depths);
  engine.executor->SetVerifyRowTokens({11, 12, 13, 14, 15, 16, 17, 18, 25});
  std::array<EngineEvent, 10> events;
  ASSERT_EQ(engine.engine->Run(events), 9u);
  ASSERT_EQ(engine.cache->tree_commits.size(), 1u);
  EXPECT_EQ(engine.cache->tree_commits.front().step_tokens, 9u);
}

// A step can be launched with a placeholder tree, whose tokens and shape the drafter provides while it runs.
TEST_F(EngineRunTest, DraftTreeIsReplacedWhileItsStepRuns) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const size_t committed = request->CommittedTokensCpu().size();

  request->SetDraftTree(std::array<int32_t, 3>{0, 0, 0}, std::array<int32_t, 4>{-1, 0, 1, 2},
                        std::array<int32_t, 4>{0, 1, 2, 3});
  // Node 2 is a second child of the root and has a child itself.
  const std::array<int32_t, 3> drafts{11, 12, 14};
  const std::array<int32_t, 4> parents{-1, 0, 0, 2};
  const std::array<int32_t, 4> depths{0, 1, 1, 2};
  EXPECT_THROW(request->ReplaceStagedDraftTree(drafts, parents, depths), std::logic_error) << "Nothing is staged yet.";
  bool replaced = false;
  engine.executor->SetExecutionCallback([&](ExecutionContext&) {
    EXPECT_THROW(request->ReplaceStagedDraftTree(std::array<int32_t, 2>{11, 12}, std::array<int32_t, 3>{-1, 0, 0},
                                                 std::array<int32_t, 3>{0, 1, 1}),
                 std::logic_error);
    request->ReplaceStagedDraftTree(drafts, parents, depths);
    EXPECT_EQ(request->CommittedTokensCpu().size(), committed);
    const auto step = request->UnprocessedTokensCpu();
    EXPECT_EQ((std::vector<int32_t>{step.end() - 3, step.end()}), (std::vector<int32_t>{11, 12, 14}));
    replaced = true;
  });
  engine.executor->SetVerifyRowTokens({12, 30, 14, 25});
  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 3u);
  EXPECT_TRUE(replaced);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 14);
  EXPECT_EQ(events[2].token, 25);
  ASSERT_EQ(engine.cache->tree_commits.size(), 1u);
  EXPECT_EQ(engine.cache->tree_commits[0].accepted_nodes, (std::vector<int32_t>{0, 2, 3}));
}

TEST_F(EngineRunTest, DraftTreeIsRejectedWithAnMtpHead) {
  model_ = LoadSyntheticPagedMtpModel();
  const int32_t eos = EosToken(*model_);
  auto engine = MakeMtpDoublesEngine(model_, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTreeTokensPerStep(3);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  ASSERT_GT(engine.engine->MaxDraftTokensPerStep(), 0u);

  EXPECT_THROW(request->SetDraftTree(std::array<int32_t, 2>{11, 12}, std::array<int32_t, 3>{-1, 0, 0},
                                     std::array<int32_t, 3>{0, 1, 1}),
               std::runtime_error);
  EXPECT_FALSE(request->HasDraftTree());
}

TEST_F(EngineRunTest, StandaloneNGramRejectsOverLimitWidthOverridesBeforeCreatingStrategy) {
  for (const auto* setting : {"max_draft_tokens", "min_adaptive_k"}) {
    SCOPED_TRACE(setting);
    auto params = std::make_shared<GeneratorParams>(*model_);
    params->SetSpeculativeNumber("ngram_size", 2);
    params->SetSpeculativeNumber(setting, Config::Speculative::kMaxStandaloneDraftTokens + 1);
    try {
      static_cast<void>(CreateGenerator(*model_, *params));
      ADD_FAILURE() << "Expected the standalone width to be rejected";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string_view{error.what()}.find("for draft-model and n-gram speculative decoding"),
                std::string_view::npos);
    }
  }
}

TEST_F(EngineRunTest, DraftTreeRejectsChildDepthThatSkipsALevel) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(4);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  // Node 2 is a child of node 1 (depth 1) but claims depth 3, which would misplace its position.
  EXPECT_THROW(request->SetDraftTree(std::array<int32_t, 2>{11, 12}, std::array<int32_t, 3>{-1, 0, 1},
                                     std::array<int32_t, 3>{0, 1, 3}),
               std::runtime_error);
  EXPECT_THROW(request->SetDraftTree(std::array<int32_t, 2>{11, 12}, std::array<int32_t, 3>{-1, 0, 0},
                                     std::array<int32_t, 3>{0, 1, 2}),
               std::runtime_error);
  EXPECT_FALSE(request->HasDraftTree());
  request->SetDraftTree(std::array<int32_t, 2>{11, 12}, std::array<int32_t, 3>{-1, 0, 1},
                        std::array<int32_t, 3>{0, 1, 2});
  EXPECT_TRUE(request->HasDraftTree());
}

TEST_F(EngineRunTest, DraftTreeRejectsMalformedSampledDistributions) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(4);
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), SampledTurnOptions(/*seed=*/4242));
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const std::array<int32_t, 1> drafts{11};
  const std::array<int32_t, 2> parents{-1, 0};
  const std::array<int32_t, 2> depths{0, 1};
  const std::array invalid{
      TargetTokenSelection{-1, {11, 12}, {0.0f, 1.0f}},
      TargetTokenSelection{-1, {11, 11}, {0.5f, 0.5f}},
      TargetTokenSelection{-1, {11, 12}, {0.5f, 0.6f}},
      TargetTokenSelection{-1, {11, 12}, {1.5f, -0.5f}},
      TargetTokenSelection{-1, {11, -1}, {0.5f, 0.5f}},
  };
  for (const auto& distribution : invalid) {
    EXPECT_THROW(request->SetDraftTree(drafts, parents, depths, std::span{&distribution, 1}),
                 std::runtime_error);
  }
  EXPECT_FALSE(request->HasDraftTree());
}

TEST_F(EngineRunTest, DraftTreeSampledNonContiguousPathAndMixedBatch) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(5);

  auto options = SampledTurnOptions(/*seed=*/4242);
  options.temperature = 1.0f;
  options.top_k = 4;
  auto tree_req = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  auto linear_peer = CreateRequestWithPrompt(engine.engine, Prompt(20));

  std::array<EngineEvent, 4> init_events;
  ASSERT_EQ(engine.engine->Run(init_events), 2u);

  // Root 0 rejects nodes 1 and 2 and accepts node 3 (tok=12). Node 3 accepts
  // child 5 (tok=14), then emits bonus 25 without examining a proposal at the leaf.
  const size_t vocab = static_cast<size_t>(model_->config_->model.vocab_size);
  auto peak_logits = [&](int32_t tok) {
    std::vector<float> row(vocab, -1000.0f);
    row.at(static_cast<size_t>(tok)) = 50.0f;
    return row;
  };
  const std::array<int32_t, 5> drafts{11, 15, 12, 13, 14};
  const std::array<int32_t, 6> parents{-1, 0, 0, 0, 1, 3};
  const std::array<int32_t, 6> depths{0, 1, 1, 1, 2, 2};
  const std::array<TargetTokenSelection, 5> dists{
      SingletonDraftDistribution(11),
      SingletonDraftDistribution(15),
      SingletonDraftDistribution(12),
      SingletonDraftDistribution(13),
      SingletonDraftDistribution(14),
  };
  tree_req->SetDraftTree(drafts, parents, depths, dists);
  engine.executor->SetVerifyRowLogits({
      peak_logits(12),  // tree node 0 -> token 12 (node 3)
      peak_logits(30),  // tree node 1 (unused)
      peak_logits(30),  // tree node 2 (unused)
      peak_logits(14),  // tree node 3 -> token 14 (node 5)
      peak_logits(31),  // tree node 4 (unused)
      peak_logits(25),  // tree node 5 -> bonus 25
      peak_logits(29),  // linear_peer single decode row -> 29
  });

  std::array<EngineEvent, 6> events;
  ASSERT_EQ(engine.engine->Run(events), 4u);
  EXPECT_EQ(events[0].request, tree_req);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].request, tree_req);
  EXPECT_EQ(events[1].token, 14);
  EXPECT_EQ(events[2].request, tree_req);
  EXPECT_EQ(events[2].token, 25);
  EXPECT_EQ(events[3].request, linear_peer);
  EXPECT_EQ(events[3].token, 29);
  ASSERT_EQ(engine.cache->tree_commits.size(), 1u);
  EXPECT_EQ(engine.cache->tree_commits[0].accepted_nodes, (std::vector<int32_t>{0, 3, 5}));
  const auto stats = engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 4u);
}

TEST_F(EngineRunTest, DraftTreeFullVocabularyRejectionSamplesResidual) {
  const int32_t eos = EosToken(*model_);
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, eos == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(1);
  auto options = SampledTurnOptions(SeedWithFirstHostDrawBetween(0.31f, 0.34f));
  options.temperature = 1.0f;
  options.top_k = 0;
  options.top_p = 1.0f;
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  const size_t vocab_size = static_cast<size_t>(model_->config_->model.vocab_size);
  constexpr int32_t proposed = 11;
  constexpr int32_t correction = 25;
  std::vector<float> logits(vocab_size, 0.0f);
  logits[correction] = std::log(4.0f * static_cast<float>(vocab_size));
  SampledCategorical selection;
  ComputeSampledCategorical(logits, 0, 1.0f, 1.0f, selection);
  ASSERT_EQ(selection.indices.size(), vocab_size);

  // The target assigns about 20% mass to all non-correction tokens. A uniform proposal over
  // those tokens is rejected by the chosen draw and leaves only the correction in the residual.
  TargetTokenSelection proposal;
  for (size_t token = 0; token < vocab_size; ++token) {
    if (token != static_cast<size_t>(correction)) {
      proposal.indices.push_back(static_cast<int32_t>(token));
      proposal.probs.push_back(1.0f / static_cast<float>(vocab_size - 1));
    }
  }
  request->SetDraftTree(std::array{proposed}, std::array<int32_t, 2>{-1, 0},
                        std::array<int32_t, 2>{0, 1}, std::span{&proposal, 1});
  engine.executor->SetVerifyRowLogits({logits, logits});

  const auto event = RunOne(*engine.engine);
  EXPECT_EQ(event.token, correction);
  const auto stats = engine.engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 1u);
  EXPECT_EQ(stats.draft_tokens_accepted, 0u);
}

TEST_F(EngineRunTest, DraftTreeStopBudgetTruncationAndRetryableRollback) {
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
  engine.cache->SetMaxDraftTokensPerStep(4);

  TurnOptions options;
  options.max_generated_tokens = 3;  // 1 token emitted at prefill + at most 2 more tokens in decode!
  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10), options);
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const auto committed_before = request->Snapshot();

  const std::array<int32_t, 3> drafts{11, 12, 13};
  const std::array<int32_t, 4> parents{-1, 0, 0, 2};
  const std::array<int32_t, 4> depths{0, 1, 1, 2};
  request->SetDraftTree(drafts, parents, depths);

  // Inject retryable post-processing failure: tree proposal and topology must remain intact for retry.
  engine.executor->SetNextFailure(ScriptedExecutionFailure::PostProcessing);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);
  EXPECT_EQ(request->Snapshot().current_sequence_length, committed_before.current_sequence_length);
  EXPECT_EQ(request->Snapshot().processed_sequence_length, committed_before.processed_sequence_length);
  EXPECT_TRUE(request->HasDraftTree());
  EXPECT_EQ(request->PendingDraftTokenCount(), 3u);
  EXPECT_TRUE(engine.cache->tree_commits.empty());

  // Retry succeeds and truncates at remaining turn token budget (2 tokens: node 2=12, node 3=13, no bonus 25).
  engine.executor->SetVerifyRowTokens({12, 30, 13, 25});
  std::array<EngineEvent, 4> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 13);
  EXPECT_TRUE(events[1].flags & EngineEventFlagTurnFinished);
  EXPECT_TRUE(request->IsTurnComplete());
  EXPECT_EQ(engine.engine->GetSpeculativeStats().draft_tokens_evaluated, 3u);
}

class DraftTreeCompositeCommitTest : public EngineRunTest, public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(CleanAndRetry, DraftTreeCompositeCommitTest, ::testing::Bool());

TEST_P(DraftTreeCompositeCommitTest, CommitsNonContiguousPagedKvAndFixedState) {
  model_ = LoadSyntheticCompositeModel();
  ScopedFailingCheckpointDevice device{*model_};
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
  auto engine = MakeCompositeDoublesEngine(model_, filler);

  // synthetic-composite has state_update.capacity = 3 -> MaxDraftTreeTokensPerStep() == 2 (root + 2 drafts).
  EXPECT_EQ(engine.engine->MaxDraftTreeTokensPerStep(), 2u);

  auto request = CreateRequestWithPrompt(engine.engine, Prompt(10));
  engine.executor->SetExecutionCallback([](ExecutionContext& context) {
    for (size_t row = 0; row < context.fixed_state_slots.size(); ++row) {
      for (const auto& binding : context.fixed_state_bindings) {
        FillFixedOutputRow(binding, row, 4.0f);
      }
    }
  });
  ASSERT_EQ(RunOne(*engine.engine).request, request);
  const size_t past_slots = static_cast<size_t>(request->ProcessedSequenceLength());
  ASSERT_EQ(past_slots, 3u);

  // Propose 2-draft branching tree: root 0 -> sibling 1 (tok=11), sibling 2 (tok=12).
  // Target verify rows {12, 30, 25} accept noncontiguous path {0, 2} + bonus 25, rejecting node 1!
  const std::array<int32_t, 2> drafts{11, 12};
  const std::array<int32_t, 3> parents{-1, 0, 0};
  const std::array<int32_t, 3> depths{0, 1, 1};
  request->SetDraftTree(drafts, parents, depths);
  EXPECT_THROW(
      request->SetDraftTree(std::array<int32_t, 3>{11, 12, 13},
                            std::array<int32_t, 4>{-1, 0, 0, 2},
                            std::array<int32_t, 4>{0, 1, 1, 2}),
      std::runtime_error);

  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    // Write distinct sentinel values per packed tree node {0 -> 100, 1 (rejected) -> 200, 2 (accepted) -> 300}
    // into both paged KV cache slots [past_slots + 0..2] and fixed state_update buffers!
    auto kv_pairs = engine.cache->KeyValueCacheForTesting().Cache();
    for (auto& [k_val, v_val] : kv_pairs) {
      auto* k_data = k_val->GetTensorMutableData<float>();
      auto* v_data = v_val->GetTensorMutableData<float>();
      k_data[past_slots + 0] = 100.0f;
      k_data[past_slots + 1] = 200.0f;
      k_data[past_slots + 2] = 300.0f;
      v_data[past_slots + 0] = -100.0f;
      v_data[past_slots + 1] = -200.0f;
      v_data[past_slots + 2] = -300.0f;
    }
    for (const auto& binding : context.fixed_state_bindings) {
      if (binding.state_update_value) {
        auto* u = binding.state_update_value->GetTensorMutableData<float>();
        const size_t elems = binding.state_update_value->GetTensorTypeAndShapeInfo()->GetElementCount() / 3;
        for (size_t t = 0; t < 3; ++t) {
          std::fill_n(u + t * elems, elems, static_cast<float>((t + 1) * 10));
        }
      }
      if (binding.state_update_capsule) {
        auto* c = binding.state_update_capsule->GetTensorMutableData<float>();
        // synthetic-composite GDN geometry: heads=2, key_heads=1, value_width=2, key_width=2, capacity=3
        // -> [decay(3*2=6), key(3*2=6), delta(3*4=12)] = 24 floats, matching FixedStatePoolTest!
        const std::array<float, 24> capsule{
            // decay: slot 0 = {0.5, 0.25}, slot 1 (rejected) = {0.0, 0.0}, slot 2 (accepted) = {1.0, 0.5}
            0.5f,
            0.25f,
            0.0f,
            0.0f,
            1.0f,
            0.5f,
            // key: slot 0 = {2, 3}, slot 1 (rejected) = {99, 99}, slot 2 (accepted) = {4, 5}
            2.0f,
            3.0f,
            99.0f,
            99.0f,
            4.0f,
            5.0f,
            // delta: slot 0 = {1, 2, 3, 4}, slot 1 (rejected) = {99, 99, 99, 99}, slot 2 (accepted) = {5, 6, 7, 8}
            1.0f,
            2.0f,
            3.0f,
            4.0f,
            99.0f,
            99.0f,
            99.0f,
            99.0f,
            5.0f,
            6.0f,
            7.0f,
            8.0f,
        };
        std::copy(capsule.begin(), capsule.end(), c);
      }
    }
  });
  engine.executor->SetVerifyRowTokens({12, 30, 25});

  if (GetParam()) {
    const auto request_before = request->Snapshot();
    const auto fixed_before = engine.cache->FixedStateSnapshot();
    ASSERT_TRUE(fixed_before);
    device.FailAfterNextFirstCompaction();
    EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagRetryable);
    ASSERT_TRUE(device.CompactedBeforeFailure());
    EXPECT_EQ(request->Snapshot().current_sequence_length, request_before.current_sequence_length);
    EXPECT_EQ(request->Snapshot().processed_sequence_length, request_before.processed_sequence_length);
    EXPECT_TRUE(request->HasDraftTree());
    EXPECT_EQ(request->PendingDraftTokenCount(), drafts.size());
    const auto fixed_after = engine.cache->FixedStateSnapshot();
    ASSERT_TRUE(fixed_after);
    EXPECT_EQ(FixedSlotFor(*fixed_after, request.get()).state_generation,
              FixedSlotFor(*fixed_before, request.get()).state_generation);
    EXPECT_TRUE(ValidateCompositeStateInvariants(
                    engine.cache->Snapshot(), *fixed_after, {request_before})
                    .empty());
    engine.executor->SetVerifyRowTokens({12, 30, 25});
  }

  std::array<EngineEvent, 3> events;
  ASSERT_EQ(engine.engine->Run(events), 2u);
  EXPECT_EQ(events[0].token, 12);
  EXPECT_EQ(events[1].token, 25);

  // Verify paged KV compacted slot (past_slots + 2) -> (past_slots + 1) and committed 5 total slots!
  auto kv_pairs = engine.cache->KeyValueCacheForTesting().Cache();
  for (auto& [k_val, v_val] : kv_pairs) {
    const auto* k_data = k_val->GetTensorData<float>();
    const auto* v_data = v_val->GetTensorData<float>();
    EXPECT_FLOAT_EQ(k_data[past_slots + 0], 100.0f);
    EXPECT_FLOAT_EQ(k_data[past_slots + 1], 300.0f);
    EXPECT_FLOAT_EQ(v_data[past_slots + 0], -100.0f);
    EXPECT_FLOAT_EQ(v_data[past_slots + 1], -300.0f);
  }

  // Verify fixed-state invariants and replayed conv/recurrent values on the next step!
  const auto fixed = engine.cache->FixedStateSnapshot();
  ASSERT_TRUE(fixed.has_value());
  EXPECT_EQ(FixedSlotFor(*fixed, request.get()).committed_tokens, 5u);
  EXPECT_TRUE(ValidateCompositeStateInvariants(
                  engine.cache->Snapshot(), *fixed, {request->Snapshot()})
                  .empty());

  bool checked_replayed_inputs = false;
  engine.executor->SetExecutionCallback([&](ExecutionContext& context) {
    for (const auto& binding : context.fixed_state_bindings) {
      const auto* in_data = binding.input->GetTensorData<float>();
      if (binding.state_update_kind == Config::Model::Decoder::StateUpdateKind::CausalConv) {
        const size_t n = FixedRowElements(*binding.input);
        EXPECT_FLOAT_EQ(in_data[n - 2], 10.0f);  // node 0
        EXPECT_FLOAT_EQ(in_data[n - 1], 30.0f);  // node 2 (skipped node 1 = 20.0f!)
      } else {
        const std::array<float, 8> expected_gdn{
            24.0f, 30.0f, 30.0f, 38.0f, 31.5f, 40.0f, 36.5f, 46.5f};
        for (size_t idx = 0; idx < expected_gdn.size(); ++idx) {
          EXPECT_FLOAT_EQ(in_data[idx], expected_gdn[idx]) << "idx=" << idx;
        }
      }
      FillFixedOutputRow(binding, 0, 1.0f);
    }
    checked_replayed_inputs = true;
  });
  engine.executor->SetForcedToken(eos);
  EXPECT_EQ(RunOne(*engine.engine).request, request);
  EXPECT_TRUE(checked_replayed_inputs);
}

// Runs the target graph on packed tree and linear rows. Tree requests on both sides of a linear one make the
// request-local parents differ from packed row indices.
TEST(EngineDraftTreeExecutionTest, MixedTreeAndLinearRequestsMatchSequentialExecution) {
  auto model = LoadSyntheticTreeModel();
  constexpr size_t kTokens = 13;
  const std::array<std::vector<int32_t>, 3> prompts{
      std::vector<int32_t>{2, 3, 5, 7, 11}, std::vector<int32_t>{4, 9}, std::vector<int32_t>{13, 17, 19}};

  // The sequential output, from the hash that synthetic-tree/generate_model.py evaluates over the whole prefix.
  std::array<std::vector<int32_t>, 3> expected;
  for (size_t i = 0; i < prompts.size(); ++i) {
    int64_t hash = 0;
    int64_t position = 0;
    const auto append = [&](int64_t token) { hash += (token + 1) * (token + 3) * ++position; };
    std::for_each(prompts[i].begin(), prompts[i].end(), append);
    while (expected[i].size() < kTokens) {
      expected[i].push_back(static_cast<int32_t>(2 + hash % 62));
      append(expected[i].back());
    }
  }

  auto engine = std::make_shared<Engine>(model);
  ASSERT_GE(engine->MaxDraftTreeTokensPerStep(), 4u);
  std::array<std::shared_ptr<Request>, 3> requests;
  std::array<std::vector<int32_t>, 3> actual;
  for (size_t i = 0; i < prompts.size(); ++i) {
    requests[i] = CreateRequestWithPrompt(engine, prompts[i]);
  }
  const auto run = [&] {
    std::array<EngineEvent, 16> events;
    const size_t count = engine->Run(events);
    ASSERT_GT(count, 0u);
    for (size_t e = 0; e < count; ++e) {
      ASSERT_EQ(events[e].flags, EngineEventFlagToken);
      const auto index = std::find(requests.begin(), requests.end(), events[e].request) - requests.begin();
      actual[index].push_back(events[e].token);
    }
  };
  while (std::any_of(actual.begin(), actual.end(), [](const auto& tokens) { return tokens.empty(); })) {
    ASSERT_NO_FATAL_FAILURE(run());
  }

  // Accept {0, 2, 4}: node 3 offers the right second token under the wrong parent.
  const std::array<int32_t, 5> parents{-1, 0, 0, 1, 2};
  const std::array<int32_t, 5> depths{0, 1, 1, 2, 2};
  size_t tree_steps = 0;
  while (actual[0].size() + 3 <= kTokens && actual[2].size() + 3 <= kTokens) {
    for (const size_t i : {size_t{0}, size_t{2}}) {
      const int32_t first = expected[i][actual[i].size()];
      const int32_t second = expected[i][actual[i].size() + 1];
      const int32_t wrong = first == 20 ? 21 : 20;
      requests[i]->SetDraftTree(std::array<int32_t, 4>{wrong, first, second, second}, parents, depths);
    }
    const std::array<size_t, 3> before{actual[0].size(), actual[1].size(), actual[2].size()};
    ASSERT_NO_FATAL_FAILURE(run());
    EXPECT_EQ(actual[0].size(), before[0] + 3);
    EXPECT_EQ(actual[1].size(), before[1] + 1);
    EXPECT_EQ(actual[2].size(), before[2] + 3);
    ++tree_steps;
  }
  EXPECT_GE(tree_steps, 3u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_accepted, 4 * tree_steps);
  for (size_t i = 0; i < prompts.size(); ++i) {
    EXPECT_EQ(actual[i], std::vector<int32_t>(expected[i].begin(), expected[i].begin() + actual[i].size()))
        << "request " << i;
  }
}

TEST_F(EngineRunTest, Fp16TransactionShortcutMatchesFp32FallbackAcrossDraftOutcomes) {
  model_->config_->search.max_length = 64;
  model_->config_->model.eos_token_id = {0};
  const int32_t eos = EosToken(*model_);
  const int32_t filler = eos == 5 ? 6 : 5;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  constexpr bool kExpectFp16FastPath = true;
#else
  constexpr bool kExpectFp16FastPath = false;
#endif

  struct Outcome {
    std::vector<std::pair<int, int32_t>> emitted;  // (request_index, token)
    std::vector<uint32_t> flags;
    std::vector<GenerationFinishReason> finish_reasons;
    std::vector<int32_t> terminal_tokens;
    std::vector<std::vector<int32_t>> committed_tokens;
    std::vector<std::pair<size_t, size_t>> prefix_commits;  // (step_tokens, kept_tokens)
    int verify_process_logits_calls{0};
  };

  auto expect_parity = [](const Outcome& fp32, const Outcome& fp16) {
    EXPECT_EQ(fp16.emitted, fp32.emitted);
    EXPECT_EQ(fp16.flags, fp32.flags);
    EXPECT_EQ(fp16.finish_reasons, fp32.finish_reasons);
    EXPECT_EQ(fp16.terminal_tokens, fp32.terminal_tokens);
    EXPECT_EQ(fp16.committed_tokens, fp32.committed_tokens);
    EXPECT_EQ(fp16.prefix_commits, fp32.prefix_commits);
  };

  // 1) Mixed draft counts in one batch (3 drafts full accept + 1 draft partial/rejected),
  //    plus a second mixed step with partial accept on request 0 and full accept on request 1.
  {
    auto run = [&](bool expose_fp16) {
      Outcome out;
      auto engine = MakeDoublesEngine(model_, /*capacity=*/16, filler);
      engine.cache->SetMaxDraftTokensPerStep(3);
      engine.executor->EnableCpuFp16Logits(expose_fp16);

      auto req0 = CreateRequestWithPrompt(engine.engine, Prompt(10));
      auto req1 = CreateRequestWithPrompt(engine.engine, Prompt(20));
      std::array<EngineEvent, 8> init_events;
      EXPECT_EQ(engine.engine->Run(init_events), 2u);

      const int process_logits_before = engine.executor->process_logits_calls;
      req0->SetDraftTokens(std::vector<int32_t>{11, 12, 13});  // 3 drafts -> all accepted + bonus 14
      req1->SetDraftTokens(std::vector<int32_t>{21});          // 1 draft -> rejected -> correction 22
      engine.executor->SetVerifyRowTokens({11, 12, 13, 14, 22, 29});

      std::array<EngineEvent, 8> events;
      const size_t n1 = engine.engine->Run(events);
      for (size_t i = 0; i < n1; ++i) {
        out.emitted.emplace_back(events[i].request == req0 ? 0 : 1, events[i].token);
        out.flags.push_back(events[i].flags);
        out.finish_reasons.push_back(events[i].finish_reason);
        out.terminal_tokens.push_back(events[i].terminal_token_id);
      }

      // Second step: req0 has 2 drafts with 1 accepted (partial), req1 has 2 drafts all accepted.
      req0->SetDraftTokens(std::vector<int32_t>{15, 16});
      req1->SetDraftTokens(std::vector<int32_t>{23, 24});
      engine.executor->SetVerifyRowTokens({15, 19, 28, 23, 24, 25});
      const size_t n2 = engine.engine->Run(events);
      for (size_t i = 0; i < n2; ++i) {
        out.emitted.emplace_back(events[i].request == req0 ? 0 : 1, events[i].token);
        out.flags.push_back(events[i].flags);
        out.finish_reasons.push_back(events[i].finish_reason);
        out.terminal_tokens.push_back(events[i].terminal_token_id);
      }

      out.verify_process_logits_calls = engine.executor->process_logits_calls - process_logits_before;
      out.committed_tokens.emplace_back(req0->TokensCpu().begin(), req0->TokensCpu().end());
      out.committed_tokens.emplace_back(req1->TokensCpu().begin(), req1->TokensCpu().end());
      for (const auto& commit : engine.cache->prefix_commits) {
        out.prefix_commits.emplace_back(commit.step_tokens, commit.kept_tokens);
      }
      return out;
    };

    const auto fp32 = run(false);
    const auto fp16 = run(true);
    expect_parity(fp32, fp16);
    EXPECT_EQ(fp32.verify_process_logits_calls, 2);
    EXPECT_EQ(fp16.verify_process_logits_calls, kExpectFp16FastPath ? 0 : 2);
    ASSERT_EQ(fp16.prefix_commits.size(), 4u);
    EXPECT_EQ(fp16.prefix_commits[0], (std::pair<size_t, size_t>{4u, 4u}));
    EXPECT_EQ(fp16.prefix_commits[1], (std::pair<size_t, size_t>{2u, 1u}));
    EXPECT_EQ(fp16.prefix_commits[2], (std::pair<size_t, size_t>{3u, 2u}));
    EXPECT_EQ(fp16.prefix_commits[3], (std::pair<size_t, size_t>{3u, 3u}));
  }

  // 2) Stop/EOS completion: accepted EOS draft in req0 and turn-limit stop in req1.
  {
    auto run = [&](bool expose_fp16) {
      Outcome out;
      auto engine = MakeDoublesEngine(model_, /*capacity=*/16, filler);
      engine.cache->SetMaxDraftTokensPerStep(3);
      engine.executor->EnableCpuFp16Logits(expose_fp16);

      auto req0 = CreateRequestWithPrompt(engine.engine, Prompt(10));
      TurnOptions capped;
      capped.max_generated_tokens = 3;  // 1 at prefill + 2 more tokens max
      auto req1 = CreateRequestWithPrompt(engine.engine, Prompt(20), capped);
      std::array<EngineEvent, 8> init_events;
      EXPECT_EQ(engine.engine->Run(init_events), 2u);

      const int process_logits_before = engine.executor->process_logits_calls;
      req0->SetDraftTokens(std::vector<int32_t>{11, eos, 13});
      req1->SetDraftTokens(std::vector<int32_t>{21, 22, 23});
      engine.executor->SetVerifyRowTokens({11, eos, 13, 14, 21, 22, 23, 24});

      std::array<EngineEvent, 8> events;
      const size_t n = engine.engine->Run(events);
      for (size_t i = 0; i < n; ++i) {
        out.emitted.emplace_back(events[i].request == req0 ? 0 : 1, events[i].token);
        out.flags.push_back(events[i].flags);
        out.finish_reasons.push_back(events[i].finish_reason);
        out.terminal_tokens.push_back(events[i].terminal_token_id);
      }
      out.verify_process_logits_calls = engine.executor->process_logits_calls - process_logits_before;
      out.committed_tokens.emplace_back(req0->TokensCpu().begin(), req0->TokensCpu().end());
      out.committed_tokens.emplace_back(req1->TokensCpu().begin(), req1->TokensCpu().end());
      for (const auto& commit : engine.cache->prefix_commits) {
        out.prefix_commits.emplace_back(commit.step_tokens, commit.kept_tokens);
      }
      EXPECT_TRUE(req0->IsTurnComplete());
      EXPECT_TRUE(req1->IsTurnComplete());
      EXPECT_EQ(req0->FinishReason(), GenerationFinishReason::EosToken);
      EXPECT_EQ(req1->FinishReason(), GenerationFinishReason::TurnLimit);
      return out;
    };

    const auto fp32 = run(false);
    const auto fp16 = run(true);
    expect_parity(fp32, fp16);
    EXPECT_EQ(fp32.verify_process_logits_calls, 1);
    EXPECT_EQ(fp16.verify_process_logits_calls, kExpectFp16FastPath ? 0 : 1);
  }

  // 3) Retryable execution failure rollback followed by clean retry.
  {
    auto run = [&](bool expose_fp16) {
      Outcome out;
      auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
      engine.cache->SetMaxDraftTokensPerStep(3);
      engine.executor->EnableCpuFp16Logits(expose_fp16);

      auto req = CreateRequestWithPrompt(engine.engine, Prompt(10));
      EXPECT_EQ(RunOne(*engine.engine).request, req);
      const auto before_rollback = req->Snapshot();

      req->SetDraftTokens(std::vector<int32_t>{11, 12});
      engine.executor->SetVerifyRowTokens({11, 12, 13});
      engine.executor->SetNextFailure(ScriptedExecutionFailure::RetryableDuringExecution);
      const auto rolled_back = RunOne(*engine.engine);
      EXPECT_EQ(rolled_back.flags, EngineEventFlagRetryable);
      EXPECT_EQ(req->CurrentSequenceLength(), before_rollback.current_sequence_length);
      EXPECT_EQ(req->ProcessedSequenceLength(), before_rollback.processed_sequence_length);
      EXPECT_EQ(req->PendingDraftTokenCount(), 2u);
      EXPECT_TRUE(engine.cache->prefix_commits.empty());

      const int process_logits_before = engine.executor->process_logits_calls;
      std::array<EngineEvent, 4> events;
      const size_t n = engine.engine->Run(events);
      for (size_t i = 0; i < n; ++i) {
        out.emitted.emplace_back(0, events[i].token);
        out.flags.push_back(events[i].flags);
        out.finish_reasons.push_back(events[i].finish_reason);
        out.terminal_tokens.push_back(events[i].terminal_token_id);
      }
      out.verify_process_logits_calls = engine.executor->process_logits_calls - process_logits_before;
      out.committed_tokens.emplace_back(req->TokensCpu().begin(), req->TokensCpu().end());
      for (const auto& commit : engine.cache->prefix_commits) {
        out.prefix_commits.emplace_back(commit.step_tokens, commit.kept_tokens);
      }
      return out;
    };

    const auto fp32 = run(false);
    const auto fp16 = run(true);
    expect_parity(fp32, fp16);
    EXPECT_EQ(fp32.verify_process_logits_calls, 1);
    EXPECT_EQ(fp16.verify_process_logits_calls, kExpectFp16FastPath ? 0 : 1);
  }

  // 4) EOS-floor fallback: CommittedSequenceLength() < TurnEosFloor() must bypass the FP16
  //    shortcut, run ProcessLogits(), mask EOS, and match the FP32 fallback identically.
  {
    auto run = [&](bool expose_fp16) {
      Outcome out;
      auto engine = MakeDoublesEngine(model_, /*capacity=*/8, filler);
      engine.cache->SetMaxDraftTokensPerStep(2);
      engine.executor->EnableCpuFp16Logits(expose_fp16);

      TurnOptions floor_opts;
      floor_opts.min_generated_tokens = 4;  // prompt + 4 > committed length after prefill
      auto req = CreateRequestWithPrompt(engine.engine, Prompt(10), floor_opts);
      EXPECT_EQ(RunOne(*engine.engine).request, req);
      EXPECT_LT(req->TurnGeneratedTokens(), *floor_opts.min_generated_tokens);

      const size_t vocab = static_cast<size_t>(model_->config_->model.vocab_size);
      const int32_t second_best = (eos == 7 || filler == 7) ? 8 : 7;
      std::vector<float> eos_peak(vocab, -10.0f);
      eos_peak[static_cast<size_t>(eos)] = 50.0f;
      eos_peak[static_cast<size_t>(second_best)] = 10.0f;
      std::vector<float> bonus_row(vocab, -10.0f);
      bonus_row[15] = 50.0f;

      const int process_logits_before = engine.executor->process_logits_calls;
      req->SetDraftTokens(std::vector<int32_t>{second_best});
      engine.executor->SetVerifyRowLogits({eos_peak, bonus_row});

      std::array<EngineEvent, 4> events;
      const size_t n = engine.engine->Run(events);
      for (size_t i = 0; i < n; ++i) {
        out.emitted.emplace_back(0, events[i].token);
        out.flags.push_back(events[i].flags);
        out.finish_reasons.push_back(events[i].finish_reason);
        out.terminal_tokens.push_back(events[i].terminal_token_id);
      }
      out.verify_process_logits_calls = engine.executor->process_logits_calls - process_logits_before;
      out.committed_tokens.emplace_back(req->TokensCpu().begin(), req->TokensCpu().end());
      for (const auto& commit : engine.cache->prefix_commits) {
        out.prefix_commits.emplace_back(commit.step_tokens, commit.kept_tokens);
      }
      EXPECT_FALSE(req->IsTurnComplete());
      return out;
    };

    const auto fp32 = run(false);
    const auto fp16 = run(true);
    expect_parity(fp32, fp16);
    EXPECT_EQ(fp32.verify_process_logits_calls, 1);
    EXPECT_EQ(fp16.verify_process_logits_calls, 1);
    ASSERT_EQ(fp16.emitted.size(), 2u);
    EXPECT_NE(fp16.emitted[0].second, eos);
    EXPECT_EQ(fp16.emitted[1].second, 15);
  }
}

}  // namespace
}  // namespace test
}  // namespace Generators
