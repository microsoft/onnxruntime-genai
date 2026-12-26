// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "qwen4_dspine2_drafter.h"

#include "../cuda_vmm_paged_tensor.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

namespace Generators {

namespace {

// The scalar inputs share one device block that a single upload fills: num_rows, anchor_token and committed_length
// (int64), gdn_hist_valid (int32[3]) and draft_noise (int64[4]), each at its own offset.
constexpr size_t kScalarStride = 32;
constexpr size_t kNumRowsOffset = 0;
constexpr size_t kAnchorOffset = kScalarStride;
constexpr size_t kLengthOffset = 2 * kScalarStride;
constexpr size_t kValidOffset = 3 * kScalarStride;
constexpr size_t kNoiseOffset = 4 * kScalarStride;
constexpr size_t kScalarBytes = 5 * kScalarStride;
// Pinned staging slots of the scalar block. A slot is rewritten only after kStagingSlots - 1 later calls, by which time the
// upload that read it has long finished: every draft of a request is followed by a verify step the host waits for.
constexpr size_t kStagingSlots = 16;

constexpr size_t kTaps = Dspine2Drafter::kGdnLayers.size();
constexpr size_t kTapRowBytes = Dspine2Drafter::kTapWidth * sizeof(uint16_t);
constexpr size_t kTapHistoryBytes = Dspine2Drafter::kHistoryRows * kTapRowBytes;
constexpr size_t kHistoryBytes = kTaps * kTapHistoryBytes;

const std::vector<int64_t> kHistoryShape{static_cast<int64_t>(kTaps), static_cast<int64_t>(Dspine2Drafter::kHistoryRows),
                                         static_cast<int64_t>(Dspine2Drafter::kTapWidth)};
const std::vector<int64_t> kStateShape{1, 32, 128, 128};
const std::vector<int64_t> kDraftShape{1, static_cast<int64_t>(Dspine2Drafter::kDrafts), 1};
const std::vector<int64_t> kScoreShape{1, static_cast<int64_t>(Dspine2Drafter::kDrafts), 1, 1};
constexpr const char* kNoiseInput = "draft_noise";       // optional
constexpr const char* kParentsOutput = "draft_parents";  // of a drafter that proposes trees, shaped as the candidate ids

struct TensorSpec {
  std::string name;
  ONNXTensorElementDataType type;
  std::vector<int64_t> shape;  // a dimension <= 0 matches any size
};

std::string ShapeToString(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

bool ShapeMatches(const std::vector<int64_t>& actual, const std::vector<int64_t>& expected) {
  if (actual.size() != expected.size()) return false;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (expected[i] > 0 && actual[i] != expected[i]) return false;
  }
  return true;
}

size_t ElementCount(const std::vector<int64_t>& shape) {
  size_t count = 1;
  for (const int64_t dim : shape) count *= static_cast<size_t>(dim);
  return count;
}

void InheritProviderOptions(const Config::SessionOptions& parent, Config::SessionOptions& child) {
  if (child.providers.empty()) {
    child.providers = parent.providers;
  }
  for (const auto& parent_provider : parent.provider_options) {
    auto child_provider = std::find_if(child.provider_options.begin(), child.provider_options.end(),
                                       [&parent_provider](const Config::ProviderOptions& provider) {
                                         return provider.name == parent_provider.name;
                                       });
    if (child_provider == child.provider_options.end()) {
      child.provider_options.push_back(parent_provider);
      continue;
    }
    if (!child_provider->device_filtering_options) {
      child_provider->device_filtering_options = parent_provider.device_filtering_options;
    }
    for (const auto& parent_option : parent_provider.options) {
      const bool overridden = std::any_of(child_provider->options.begin(), child_provider->options.end(),
                                          [&parent_option](const Config::NamedString& option) {
                                            return option.first == parent_option.first;
                                          });
      if (!overridden) {
        child_provider->options.push_back(parent_option);
      }
    }
  }
}

}  // namespace

std::unique_ptr<Config> CreateDspine2DrafterConfig(const Config& config) {
  const auto& dspine2 = config.model.dflash2;
  if (!dspine2.is_dspine2) {
    throw std::logic_error("CreateDspine2DrafterConfig requires a model.dspine2 section.");
  }
  if (config.model.mtp.IsEnabled()) {
    throw std::runtime_error("An Engine model cannot configure both model.mtp and model.dspine2.");
  }
  if (dspine2.filename.empty()) {
    throw std::runtime_error("model.dspine2.filename is required to create a DSpine2 drafter.");
  }
  if (dspine2.run_options) {
    for (const auto& [name, value] : *dspine2.run_options) {
      if (name == "disable_synchronize_execution_providers" && value == "1") {
        throw std::runtime_error("model.dspine2.run_options cannot disable execution-provider synchronization.");
      }
    }
  }

  auto projected = std::make_unique<Config>(config);
  // The projection inherits the target's already-resolved settings; replaying a runtime profile of the target package could
  // let a decoder filename overlay replace the drafter graph.
  projected->runtime_profiles.clear();
  auto& decoder = projected->model.decoder;
  decoder.filename = dspine2.filename;
  // The drafter reads the target's KV cache through explicit bindings and owns no cache of its own.
  decoder.kv_cache.reset();
  if (dspine2.session_options) {
    decoder.session_options = *dspine2.session_options;
    InheritProviderOptions(config.model.decoder.session_options, decoder.session_options);
  }
  const auto target_vmm_policy =
      ElasticKvMoeCoordinator::ResolveConfigPolicy(config.model.decoder.session_options.config_entries);
  const bool drafter_has_explicit_vmm = std::any_of(
      decoder.session_options.config_entries.begin(), decoder.session_options.config_entries.end(),
      [](const Config::NamedString& entry) { return entry.first == ElasticKvMoeCoordinator::kVmmDemandPagingSessionKey; });
  if (!drafter_has_explicit_vmm && target_vmm_policy.vmm_enabled) {
    decoder.session_options.config_entries.emplace_back(ElasticKvMoeCoordinator::kVmmDemandPagingSessionKey, "1");
  }
  decoder.run_options = dspine2.run_options;
  decoder.shared_initializers = dspine2.shared_initializers;
  decoder.gguf_initializers = dspine2.gguf_initializers;
  decoder.inputs.past_key_scale_names.clear();
  decoder.inputs.past_value_scale_names.clear();
  decoder.outputs.present_key_scale_names.clear();
  decoder.outputs.present_value_scale_names.clear();
  decoder.state_groups.reset();
  decoder.sliding_window.reset();
  projected->model.embedding.filename.clear();
  return projected;
}

Dspine2Drafter::Dspine2Drafter(std::shared_ptr<BlockDrafterModel> model, Qwen4Plane& plane, void* stream,
                               const OrtMemoryInfo& memory_info, std::span<OrtValue* const> kv_cache)
    : model_{std::move(model)}, plane_{plane}, stream_{stream}, memory_info_{memory_info} {
  if (!model_ || !model_->session_) throw std::invalid_argument("The DSpine2 drafter needs its session.");
  if (kv_cache.size() != 2 * kQsaLayers.size()) {
    throw std::invalid_argument("The DSpine2 drafter binds " + std::to_string(2 * kQsaLayers.size()) +
                                " KV tensors, not " + std::to_string(kv_cache.size()) + ".");
  }
  const SessionInfo& info = model_->session_info_;
  OrtSession& session = *model_->session_;

  // Inputs: every one is known, with the type and shape of the package contract.
  std::vector<TensorSpec> inputs{
      {"aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, {static_cast<int64_t>(kBlockRows), static_cast<int64_t>(kAuxWidth)}},
      {"num_rows", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}},
      {"anchor_token", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}},
      {"committed_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}},
      {"gdn_hist", ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, kHistoryShape},
      {"gdn_hist_valid", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {static_cast<int64_t>(kHistoryRows)}},
  };
  for (const int layer : kQsaLayers) {
    for (const char* kind : {"key_", "value_"}) {
      inputs.push_back({kind + std::to_string(layer), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {1, 2, 0, 256}});
    }
  }
  for (const int layer : kGdnLayers) {
    inputs.push_back({"gdn_state_" + std::to_string(layer), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kStateShape});
  }
  accepts_noise_ = info.HasInput(kNoiseInput);
  if (accepts_noise_) inputs.push_back({kNoiseInput, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {4}});
  std::set<std::string> known;
  for (const TensorSpec& spec : inputs) {
    known.insert(spec.name);
    if (!info.HasInput(spec.name)) {
      throw std::runtime_error("The DSpine2 drafter graph lacks the input " + spec.name + ".");
    }
    const auto shape = info.GetInputShape(spec.name);
    if (info.GetInputDataType(spec.name) != spec.type || !ShapeMatches(shape, spec.shape)) {
      throw std::runtime_error("The DSpine2 drafter input " + spec.name + " has element type " +
                               std::to_string(static_cast<int>(info.GetInputDataType(spec.name))) + " and shape " +
                               ShapeToString(shape) + "; the package contract is element type " +
                               std::to_string(static_cast<int>(spec.type)) + " and shape " + ShapeToString(spec.shape) +
                               " (a dimension of 0 is symbolic).");
    }
  }
  for (const std::string& name : info.GetInputNames()) {
    if (!known.count(name)) throw std::runtime_error("The DSpine2 drafter graph has the unsupported input " + name + ".");
  }

  drafts_trees_ = info.HasOutput(kParentsOutput);
  std::vector<TensorSpec> outputs{
      {"draft_candidate_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, kDraftShape},
      {"draft_scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, kScoreShape},
      {"gdn_hist_out", ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, kHistoryShape},
  };
  if (drafts_trees_) outputs.push_back({kParentsOutput, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, kDraftShape});
  for (const TensorSpec& spec : outputs) {
    if (!info.HasOutput(spec.name)) {
      throw std::runtime_error("The DSpine2 drafter graph lacks the output " + spec.name + ".");
    }
    const auto shape = info.GetOutputShape(spec.name);
    if (info.GetOutputDataType(spec.name) != spec.type || !ShapeMatches(shape, spec.shape)) {
      throw std::runtime_error("The DSpine2 drafter output " + spec.name + " has element type " +
                               std::to_string(static_cast<int>(info.GetOutputDataType(spec.name))) + " and shape " +
                               ShapeToString(shape) + "; the package contract is element type " +
                               std::to_string(static_cast<int>(spec.type)) + " and shape " + ShapeToString(spec.shape) + ".");
    }
  }

  // Check the KV tensors the engine hands over against the graph's inputs.
  for (size_t i = 0; i < kv_cache.size(); ++i) {
    const std::string name = std::string{i % 2 == 0 ? "key_" : "value_"} + std::to_string(kQsaLayers[i / 2]);
    if (kv_cache[i] == nullptr) throw std::invalid_argument("The DSpine2 drafter has no KV tensor for " + name + ".");
    const auto kv_info = kv_cache[i]->GetTensorTypeAndShapeInfo();
    const auto shape = kv_info->GetShape();
    if (kv_info->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || shape.size() != 4 || shape[0] != 1 ||
        shape[1] != 2 || shape[2] <= 0 || shape[3] != 256) {
      throw std::runtime_error("The target's KV tensor for " + name + " has shape " + ShapeToString(shape) +
                               "; the DSpine2 drafter reads INT8 [1, 2, capacity, 256].");
    }
  }

  aux_ = PlaneBuffer(plane_, kBlockRows * kAuxWidth * sizeof(uint16_t), stream_);
  scalars_ = PlaneBuffer(plane_, kScalarBytes, stream_);
  history_ = PlaneBuffer(plane_, kHistoryBytes, stream_);
  history_scratch_ = PlaneBuffer(plane_, kHistoryBytes, stream_);
  history_out_ = PlaneBuffer(plane_, kHistoryBytes, stream_);
  for (auto& state : states_) state = PlaneBuffer(plane_, kStateBytes, stream_);
  proposal_ = PlaneBuffer(plane_, kProposalBytes, stream_);
  staging_ring_ = PlaneHostBuffer(plane_, kStagingSlots * kScalarBytes);
  proposal_host_ = PlaneHostBuffer(plane_, kProposalBytes);

  binding_ = OrtIoBinding::Create(session);
  const auto bind = [&](const std::string& name, bool input, const PlaneBuffer& buffer, size_t offset,
                        const std::vector<int64_t>& shape, ONNXTensorElementDataType type) {
    const size_t bytes = ElementCount(shape) * Ort::SizeOf(type);
    if (offset + bytes > buffer.size()) throw std::logic_error("The DSpine2 tensor " + name + " exceeds its buffer.");
    values_.push_back(OrtValue::CreateTensor(memory_info_, buffer.data() + offset, bytes, std::span<const int64_t>(shape), type));
    if (input) {
      binding_->BindInput(name.c_str(), *values_.back());
    } else {
      binding_->BindOutput(name.c_str(), *values_.back());
    }
  };
  bind("aux_hidden_states", true, aux_, 0, {static_cast<int64_t>(kBlockRows), static_cast<int64_t>(kAuxWidth)},
       ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  bind("num_rows", true, scalars_, kNumRowsOffset, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  bind("anchor_token", true, scalars_, kAnchorOffset, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  bind("committed_length", true, scalars_, kLengthOffset, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  bind("gdn_hist_valid", true, scalars_, kValidOffset, {static_cast<int64_t>(kHistoryRows)},
       ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  if (accepts_noise_) bind(kNoiseInput, true, scalars_, kNoiseOffset, {4}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  bind("gdn_hist", true, history_, 0, kHistoryShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  for (size_t i = 0; i < kv_cache.size(); ++i) {
    const std::string name = std::string{i % 2 == 0 ? "key_" : "value_"} + std::to_string(kQsaLayers[i / 2]);
    binding_->BindInput(name.c_str(), *kv_cache[i]);
  }
  for (size_t tap = 0; tap < kTaps; ++tap) {
    bind("gdn_state_" + std::to_string(kGdnLayers[tap]), true, states_[tap], 0, kStateShape,
         ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  }
  bind("draft_candidate_ids", false, proposal_, 0, kDraftShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  bind("draft_scores", false, proposal_, kScoresOffset, kScoreShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  if (drafts_trees_) bind(kParentsOutput, false, proposal_, kParentsOffset, kDraftShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  bind("gdn_hist_out", false, history_out_, 0, kHistoryShape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  // The validity flags are tracked on the host, and a debug export may add more outputs: a captured graph needs every output
  // at a fixed address, so they all land in scratch buffers.
  for (const std::string& name : session.GetOutputNames()) {
    if (name == "draft_candidate_ids" || name == "draft_scores" || name == kParentsOutput || name == "gdn_hist_out") continue;
    const auto shape = info.GetOutputShape(name);
    if (shape.empty() || std::any_of(shape.begin(), shape.end(), [](int64_t dim) { return dim <= 0; })) {
      throw std::runtime_error("The DSpine2 drafter output " + name + " has the dynamic shape " + ShapeToString(shape) +
                               "; only outputs of a fixed shape can be captured in a CUDA graph.");
    }
    const auto type = info.GetOutputDataType(name);
    extra_outputs_.emplace_back(plane_, ElementCount(shape) * Ort::SizeOf(type), stream_);
    bind(name, false, extra_outputs_.back(), 0, shape, type);
  }

  run_options_ = OrtRunOptions::Create();
  if (model_->config_->model.decoder.run_options) {
    for (const auto& entry : *model_->config_->model.decoder.run_options) {
      if (entry.first != "gpu_graph_id" && entry.first != "disable_synchronize_execution_providers") {
        run_options_->AddConfigEntry(entry.first.c_str(), entry.second.c_str());
      }
    }
  }
  if (IsGraphCaptureEnabled(model_->config_->model.decoder.session_options)) {
    // The shapes and addresses never change, so one graph serves every call. Run() returns once the work is enqueued: the
    // drafter shares the engine's stream, which orders it against everything else.
    annotation_id_ = graph_ids_.Id(GraphAnnotationIds::Key{1});
    run_options_->AddConfigEntry("gpu_graph_id", std::to_string(annotation_id_).c_str());
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  plane_.Check(plane_.stream_sync(stream_), "DSpine2 drafter buffers");
}

Dspine2Drafter::~Dspine2Drafter() {
  Release();
}

void Dspine2Drafter::Release() noexcept {
  if (model_ && model_->session_) {
#if ORT_API_VERSION >= 27
    graph_ids_.ForEachAssignedId([this](int annotation_id) {
      try {
        model_->session_->ReleaseCapturedGraph(annotation_id);
      } catch (...) {
      }
    });
#endif
    try {
      plane_.stream_sync(stream_);
    } catch (...) {
    }
  }
  graph_ids_.Clear();
  binding_.reset();
  values_.clear();
  if (model_) model_->session_.reset();
}

void Dspine2Drafter::Reset() {
  history_count_ = 0;
  plane_.Check(plane_.device_memset(history_.data(), 0, history_.size(), stream_), "clear the DSpine2 tap history");
}

void Dspine2Drafter::IngestChunk(const uint8_t* aux_rows, size_t rows) {
  if (aux_rows == nullptr || rows == 0) return;
  const size_t kept = std::min(rows, kHistoryRows);
  const size_t row_bytes = kAuxWidth * sizeof(uint16_t);
  // The new history is the last kHistoryRows of the old history followed by the chunk's rows; it is assembled aside because
  // a copy within the history would overlap itself.
  for (size_t tap = 0; tap < kTaps; ++tap) {
    uint8_t* scratch = history_scratch_.data() + tap * kTapHistoryBytes;
    if (kept < kHistoryRows) {
      plane_.Check(plane_.memcpy_d2d(scratch, history_.data() + tap * kTapHistoryBytes + kept * kTapRowBytes,
                                     (kHistoryRows - kept) * kTapRowBytes, stream_),
                   "shift the DSpine2 tap history");
    }
    const uint8_t* source = aux_rows + (rows - kept) * row_bytes + (kGdnTapColumn + tap * kTapWidth) * sizeof(uint16_t);
    plane_.Check(plane_.memcpy2d_d2d(scratch + (kHistoryRows - kept) * kTapRowBytes, kTapRowBytes, source, row_bytes,
                                     kTapRowBytes, kept, stream_),
                 "ingest the DSpine2 tap rows");
  }
  plane_.Check(plane_.memcpy_d2d(history_.data(), history_scratch_.data(), kHistoryBytes, stream_),
               "store the DSpine2 tap history");
  history_count_ = std::min(kHistoryRows, history_count_ + kept);
}

void Dspine2Drafter::Propose(const uint8_t* aux_rows, size_t rows, int32_t anchor_token, int64_t committed_length,
                             const Noise& noise) {
  if (aux_rows == nullptr || rows == 0) {
    throw std::invalid_argument("The DSpine2 drafter needs the auxiliary rows of at least one committed token.");
  }
  if (committed_length < 1) throw std::invalid_argument("The DSpine2 drafter needs a committed length of at least one.");
  const size_t used = std::min(rows, kBlockRows);
  const size_t row_bytes = kAuxWidth * sizeof(uint16_t);
  // The graph folds the rows it reads into the history, so the history has to end with the row before them.
  if (rows > used) IngestChunk(aux_rows, rows - used);
  plane_.Check(plane_.memcpy_d2d(aux_.data(), aux_rows + (rows - used) * row_bytes, used * row_bytes, stream_),
               "copy the DSpine2 auxiliary rows");

  auto* staging = reinterpret_cast<uint8_t*>(staging_ring_.data()) + staging_index_ * kScalarBytes;
  staging_index_ = (staging_index_ + 1) % kStagingSlots;
  std::memset(staging, 0, kScalarBytes);
  const int64_t num_rows = static_cast<int64_t>(used);
  const int64_t anchor = anchor_token;
  std::memcpy(staging + kNumRowsOffset, &num_rows, sizeof(num_rows));
  std::memcpy(staging + kAnchorOffset, &anchor, sizeof(anchor));
  std::memcpy(staging + kLengthOffset, &committed_length, sizeof(committed_length));
  int32_t valid[kHistoryRows] = {};
  for (size_t i = kHistoryRows - history_count_; i < kHistoryRows; ++i) valid[i] = 1;
  std::memcpy(staging + kValidOffset, valid, sizeof(valid));
  if (noise.noise_scale != 0.0f) {
    if (!accepts_noise_) throw std::logic_error("The DSpine2 drafter graph has no input for the sampling noise.");
    std::memcpy(staging + kNoiseOffset, &noise.key, sizeof(noise.key));
    std::memcpy(staging + kNoiseOffset + 8, &committed_length, sizeof(committed_length));
    std::memcpy(staging + kNoiseOffset + 16, &noise.edge_scale, sizeof(float));
    std::memcpy(staging + kNoiseOffset + 20, &noise.noise_scale, sizeof(float));
  }
  plane_.Check(plane_.memcpy_h2d(scalars_.data(), staging, kScalarBytes, stream_), "upload the DSpine2 scalars");

  model_->session_->Run(run_options_.get(), *binding_);

  plane_.Check(plane_.memcpy_d2d(history_.data(), history_out_.data(), kHistoryBytes, stream_),
               "carry the DSpine2 tap history");
  history_count_ = std::min(kHistoryRows, history_count_ + used);
}

Dspine2Drafter::Proposal Dspine2Drafter::ReadProposal() {
  plane_.Check(plane_.memcpy_d2h(proposal_host_.data(), proposal_.data(), kProposalBytes, stream_), "read the DSpine2 drafts");
  plane_.Check(plane_.stream_sync(stream_), "read the DSpine2 drafts");
  const auto* host = reinterpret_cast<const uint8_t*>(proposal_host_.data());
  Proposal proposal{};
  std::memcpy(proposal.tokens.data(), host, sizeof(proposal.tokens));
  if (drafts_trees_) {
    std::memcpy(proposal.parents.data(), host + kParentsOffset, sizeof(proposal.parents));
    std::memcpy(proposal.log_probs.data(), host + kScoresOffset, sizeof(proposal.log_probs));
  } else {
    std::iota(proposal.parents.begin(), proposal.parents.end(), 0);
  }
  return proposal;
}

}  // namespace Generators
