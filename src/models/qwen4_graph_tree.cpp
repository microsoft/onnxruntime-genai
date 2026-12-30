// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Speculative tree (UBTree) verification of the Qwen4 graph plane, one request slot.
//
// A step verifies the root (the pending token) and up to verify_rows_ - 1 nodes of a tree the UBTree drafter proposes
// from its candidate lattice, in topological rows: the target graph takes tree_parent_ids, so every row sees its
// ancestors (GatedDeltaNet states, causal convolutions, the QSA indexer) and attends to the cache rows of its path. The
// tree is walked on the host: greedy steps follow the target's argmax rows, sampled steps draw the request's token at
// each visited node and follow the matching child, both lossless. The accepted rows are then compacted into a prefix
// (compact captures, QSA KV rows, drafter features), the QSA index blocks the path closed are pooled again (the graph
// pools them in row order) and the path's transitions are replayed from the pre-step bank, as a linear step of the same
// length would be. The device walks the tree of a greedy step as well, and drafts the next tree from the result while
// the host is still waiting for it (DraftTreeAhead).

#include "block_drafter.h"
#include "generator/generators.h"
#include "logging.h"
#include "qwen4_graph.h"
#include "../qwen4_plane/qwen4_sample_noise.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace Generators {

namespace {

bool HasPrefix(const std::string& value, const char* prefix) { return value.rfind(prefix, 0) == 0; }

size_t ShapeElements(const std::vector<int64_t>& shape) {
  size_t count = 1;
  for (int64_t d : shape) count *= static_cast<size_t>(d < 0 ? 1 : d);
  return count;
}

std::string LayerOfStateUpdate(const std::string& name) {  // "state_update.<layer>.<kind>"
  const size_t dot1 = name.find('.');
  const size_t dot2 = name.find('.', dot1 + 1);
  return name.substr(dot1 + 1, dot2 - dot1 - 1);
}

}  // namespace

uint8_t* Qwen4GraphEngine::TreeLinearParents(int64_t rows) {
  if (!tree_linear_parents_.data() || static_cast<size_t>(std::max<int64_t>(rows, 1)) * sizeof(int32_t) >
                                          tree_linear_parents_.size()) {
    throw std::runtime_error("qwen4_graph: " + std::to_string(rows) +
                             " linear rows exceed the tree_parent_ids buffer of the target");
  }
  return tree_linear_parents_.data();
}

Qwen4TreeRowsDesc Qwen4GraphEngine::TreeKvRows(const std::string& name, const DevTensor& tensor, int slot) const {
  return Qwen4TreeKvRows(name, tensor.ptr + slot * store_slot_bytes_.at(name), store_slot_shape_.at(name),
                         static_cast<size_t>(Ort::SizeOf(tensor.type)));
}

void Qwen4GraphEngine::BuildTreeCommitDescs() {
  const size_t capacity = static_cast<size_t>(state_update_capacity_);

  // tree_qsa_constants.txt: the float32 QSA key norms and indexer rotary tables the commit re-pools index blocks with,
  //   qwen4_tree_qsa_consts 1 / file <bin> / epsilon <eps> / width <rotary width> / rows <positions> /
  //   cos <offset> / sin <offset> / knorm <layer> <offset> ... (byte offsets into <bin>).
  const std::filesystem::path root{model_.config_->config_path.string()};
  // No request is longer than the target's own rotary table allows, however many blocks the KV cache has.
  const auto constants = ParseQwen4TreeQsaConstantsIndex(
      root / "tree_qsa_constants.txt",
      static_cast<size_t>(ResolveQwen4MaxRequestLength(static_cast<uint64_t>(capacity_),
                                                       model_.config_->model.context_length, model_.target_limits_,
                                                       verify_rows_)));
  // Rows the KV capacity can address (index blocks start at multiples of 4 below it).
  const size_t used_rows = std::min(constants.rows, static_cast<size_t>(capacity_) + 64);
  const size_t norm_bytes = constants.knorm_offsets.size() * 128 * sizeof(float);
  const size_t table_bytes = used_rows * static_cast<size_t>(constants.width) * sizeof(float);
  std::vector<uint8_t> host(norm_bytes + 2 * table_bytes);
  {
    // The index parser refuses absolute paths and '..'; a symlink must not lead out of the model folder either.
    std::filesystem::path canonical_root = std::filesystem::weakly_canonical(root);
    if (canonical_root.filename().empty()) canonical_root = canonical_root.parent_path();
    const std::filesystem::path data_path = std::filesystem::weakly_canonical(root / constants.file);
    const auto mismatch =
        std::mismatch(canonical_root.begin(), canonical_root.end(), data_path.begin(), data_path.end());
    if (mismatch.first != canonical_root.end() || mismatch.second == data_path.end())
      throw std::runtime_error("qwen4_graph: the tree QSA constants file must resolve inside the model folder: " +
                               constants.file);
    std::ifstream data(data_path, std::ios::binary);
    if (!data) throw std::runtime_error("qwen4_graph: cannot open " + constants.file);
    size_t at = 0;
    for (const auto& entry : constants.knorm_offsets) {
      data.seekg(static_cast<std::streamoff>(entry.second));
      data.read(reinterpret_cast<char*>(host.data() + at), 128 * sizeof(float));
      at += 128 * sizeof(float);
    }
    for (const size_t offset : {constants.cos_offset, constants.sin_offset}) {
      data.seekg(static_cast<std::streamoff>(offset));
      data.read(reinterpret_cast<char*>(host.data() + at), static_cast<std::streamsize>(table_bytes));
      at += table_bytes;
    }
    if (!data) throw std::runtime_error("qwen4_graph: short read of " + constants.file);
  }
  tree_qsa_constants_ = PlaneBuffer(plane_, host.size(), stream_);
  plane_.Check(plane_.memcpy_h2d(tree_qsa_constants_.data(), host.data(), host.size(), stream_), "tree QSA constants");
  SyncStream();  // `host` dies here
  std::map<int, const float*> knorm_of;
  {
    size_t at = 0;
    for (const auto& entry : constants.knorm_offsets) {
      knorm_of[entry.first] = reinterpret_cast<const float*>(tree_qsa_constants_.data() + at);
      at += 128 * sizeof(float);
    }
  }
  const auto* cos_table = reinterpret_cast<const float*>(tree_qsa_constants_.data() + norm_bytes);
  const auto* sin_table = reinterpret_cast<const float*>(tree_qsa_constants_.data() + norm_bytes + table_bytes);

  // Linear runs of the target (prefill chunks) feed -2 for every row.
  {
    const size_t linear_rows = (static_cast<size_t>(capacity_) + 64) * static_cast<size_t>(max_batch_);
    tree_linear_parents_ = PlaneBuffer(plane_, linear_rows * sizeof(int32_t), stream_);
    std::vector<int32_t> fill(linear_rows, -2);
    plane_.Check(
        plane_.memcpy_h2d(tree_linear_parents_.data(), fill.data(), linear_rows * sizeof(int32_t), stream_),
        "linear tree parents");
    SyncStream();
  }

  std::vector<Qwen4TreePoolDesc> pool[2][kMaxBatch];
  for (const auto& [name, tensor] : state_update_tensors_) {
    const std::string layer = LayerOfStateUpdate(name);
    const size_t element = static_cast<size_t>(Ort::SizeOf(tensor->type));
    const size_t total = ShapeElements(su_slot_shape_.at(name));
    if (total % capacity != 0) throw std::runtime_error("qwen4_graph: unexpected capture shape of " + name);
    const size_t per_row = total / capacity;  // elements of one captured row
    const auto add_rows = [&](size_t offset, size_t row_bytes) {
      for (int b = 0; b < 2; ++b) {
        for (int s = 0; s < max_batch_; ++s) {
          Qwen4TreeRowsDesc d{};
          d.base = StateUpdateTensor(name, b).ptr + offset + s * su_slot_bytes_.at(name);
          d.row_stride = d.row_bytes = row_bytes;
          d.set_count = 1;
          tree_capture_descs_[b][s].push_back(d);
        }
      }
    };
    if (name.find(".recurrent_capsule") != std::string::npos) {
      // struct of arrays: decay [capacity, heads_v], key [capacity, heads_k * key width], delta [capacity, heads_v *
      // value width] (float32), each moved as its own row set.
      const std::string state_name = "past_key_values." + layer + ".recurrent_state";
      const auto& state_shape = bank_slot_shape_.at(state_name);  // [1, heads_v, value width, key width]
      if (state_shape.size() != 4)
        throw std::runtime_error("qwen4_graph: unexpected recurrent state shape of " + state_name);
      const size_t heads_v = static_cast<size_t>(state_shape[1]);
      const size_t value_width = static_cast<size_t>(state_shape[2]);
      const size_t decay_width = heads_v;
      const size_t delta_width = heads_v * value_width;
      if (per_row <= decay_width + delta_width)
        throw std::runtime_error("qwen4_graph: unexpected capsule width of " + name);
      const size_t key_width = per_row - decay_width - delta_width;
      size_t offset = 0;
      for (const size_t set_width : {decay_width, key_width, delta_width}) {
        add_rows(offset, set_width * element);
        offset += capacity * set_width * element;
      }
      continue;
    }
    add_rows(0, per_row * element);
    if (name.find(".indexer_value") != std::string::npos) {
      if (per_row != 128 || tensor->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("qwen4_graph: tree verification expects float32 [capacity, 128] indexer captures: " +
                                 name);
      const std::string base = "past_key_values." + layer + ".";
      const DevTensor& index_key = *shared_.at(base + "index_key");
      const DevTensor& index_buffer = *banks_[0].tensors.at(base + "index_buffer");
      if (index_key.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          index_buffer.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("qwen4_graph: tree verification expects float32 index key states: " + base +
                                 "index_key");
      const auto knorm = knorm_of.find(std::stoi(layer));
      if (knorm == knorm_of.end())
        throw std::runtime_error("qwen4_graph: tree_qsa_constants lack the key norm of layer " + layer);
      for (int b = 0; b < 2; ++b) {
        Qwen4TreePoolDesc p{};
        p.knorm = knorm->second;
        p.cos = cos_table;
        p.sin = sin_table;
        p.width = constants.width;
        p.epsilon = constants.epsilon;
        // The kernel skips blocks from state_capacity on: none may start past the rotary rows.
        p.state_capacity = static_cast<int32_t>(std::min<size_t>(
            static_cast<size_t>(shared_slot_shape_.at(base + "index_key").at(1)), (used_rows + 3) / 4));
        for (int s = 0; s < max_batch_; ++s) {
          p.index_key = reinterpret_cast<float*>(index_key.ptr + s * shared_slot_bytes_.at(base + "index_key"));
          p.buffer = reinterpret_cast<const float*>(banks_[b].tensors.at(base + "index_buffer")->ptr +
                                                    s * bank_slot_bytes_.at(base + "index_buffer"));
          p.lengths = reinterpret_cast<const int32_t*>(banks_[b].tensors.at(base + "index_lengths")->ptr +
                                                       s * bank_slot_bytes_.at(base + "index_lengths"));
          p.raw_keys = reinterpret_cast<const float*>(StateUpdateTensor(name, b).ptr + s * su_slot_bytes_.at(name));
          pool[b][s].push_back(p);
        }
      }
    }
  }
  tree_pool_count_ = static_cast<int>(pool[0][0].size());
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < max_batch_; ++s) {
      const auto& descs = pool[b][s];
      const size_t bytes = descs.size() * sizeof(Qwen4TreePoolDesc);
      if (bytes == 0) continue;
      tree_pool_descs_dev_[b][s] = PlaneBuffer(plane_, bytes, stream_);
      plane_.Check(plane_.memcpy_h2d(tree_pool_descs_dev_[b][s].data(), descs.data(), bytes, stream_),
                   "tree pool descriptors");
    }
  }
  // Captures, the QSA KV rows (2 per layer) and the drafter features of the step.
  size_t kv_count = 0;
  for (const auto& [name, tensor] : store_) {
    if (!HasPrefix(name, "past_key_values.")) continue;
    // Refuse a cache CommitTreePath cannot move now rather than at the first accepted draft.
    static_cast<void>(TreeKvRows(name, *tensor, 0));
    ++kv_count;
  }
  const size_t max_descs = tree_capture_descs_[0][0].size() + kv_count + 1;
  tree_desc_stride_ = max_descs * sizeof(Qwen4TreeRowsDesc);
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < max_batch_; ++s) {
      tree_rows_descs_dev_[b][s] = PlaneBuffer(plane_, tree_desc_stride_, stream_);
    }
  }
  tree_desc_host_ = PlaneHostBuffer(plane_, tree_desc_stride_ * max_batch_);
  SyncStream();
  const std::string profile = GetQwen4Env("TREE_PROFILE");
  tree_profile_ = profile == "1" || profile == "2";
  tree_profile_verbose_ = profile == "2";
  if (g_log.enabled)
    Log("qwen4_graph") << "tree verification: " << verify_rows_ << " rows, " << tree_capture_descs_[0][0].size()
                       << " capture row sets, " << kv_count << " KV caches, " << tree_pool_count_ << " QSA layers"
                       << std::endl;
}

namespace {
struct TreePhaseTimer {
  TreePhaseTimer(bool enabled_in, double& total_in) : enabled{enabled_in}, total{total_in} {}
  bool enabled;
  double& total;
  std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};
  ~TreePhaseTimer() {
    if (enabled) total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
};
}  // namespace

bool Qwen4GraphEngine::SharedNoiseActive(int slot) const {
  const auto& sampling = sampled_draft_callbacks_[slot];
  return tree_mode_ && token_samplers_[slot] && sampling.target_distribution && sampling.uniform && sampling.temperature > 0.0f &&
         model_.config_->model.dflash2.sampled_proposal == Config::Model::Dflash2::SampledProposal::SharedNoise;
}

void ApplyQwen4SharedNoise(BlockDrafterLattice& lattice, uint64_t key, int64_t root_position, float edge_scale, float noise_scale) {
  const size_t k = lattice.top_k;
  for (size_t step = 0; step < lattice.Steps(); ++step) {
    const uint64_t position_key = Qwen4PositionNoiseKey(key, root_position + static_cast<int64_t>(step) + 1);
    for (size_t j = 0; j < k; ++j) {
      const float noise = noise_scale * Qwen4GumbelNoise(position_key, lattice.candidate_ids[step * k + j]);
      for (size_t i = 0; i < k; ++i) {
        float& score = lattice.scores[(step * k + i) * k + j];
        if (score > -0.5f * std::numeric_limits<float>::max()) score = score * edge_scale + noise;
      }
    }
  }
}

int Qwen4GraphEngine::TreeDraftBudget() const {
  // speculative.max_draft_tokens limits the drafts of a step here as for every drafter; the unused rows are padding.
  return std::min({model_.config_->model.dflash2.tree_budget, verify_rows_ - 1,
                   std::max(1, model_.config_->speculative.max_draft_tokens)});
}

void Qwen4GraphEngine::DraftTreeSlot(const uint8_t* features, size_t rows, size_t position, int32_t anchor) {
  const TreePhaseTimer timer{tree_profile_, tree_seconds_[0]};
  if (!features || rows == 0) throw std::runtime_error("UBTree decode requires committed feature rows");
  if (dspine2_) {
    DraftDspine2Tree(features, rows, anchor);
    return;
  }
  std::optional<TreePhaseTimer> sub_timer;
  sub_timer.emplace(tree_profile_, tree_seconds_[4]);
  const int64_t shape[2] = {int64_t(rows), int64_t(dflash_width_)};
  Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auxiliary.ort_tensor_ = OrtValue::CreateTensor(*memory_info_, const_cast<uint8_t*>(features),
                                                 rows * dflash_width_ * 2, std::span<const int64_t>(shape, 2),
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  Dflash2Drafter::Feed feed{};
  feed.request = const_cast<Request*>(SlotRequestKey(0));
  feed.aux_row_count = rows;
  feed.first_position = position;
  feed.anchor_token = anchor;
  feed.draft_eligible = true;
  feed.wants_drafts = true;
  feed.wants_lattice = true;
  std::vector<std::vector<int32_t>> drafts;
  std::vector<Dflash2Lattice> lattices;
  const auto propose_start = std::chrono::steady_clock::now();
  ResetDraftKvRows();
  if (!dflash_->Propose(auxiliary, {&feed, 1}, drafts, nullptr, &lattices, /*device_selection=*/false))
    throw std::runtime_error("UBTree decode could not ingest the committed target features");
  if (tree_profile_verbose_) {
    const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - propose_start).count();
    if (ms > 2.0)
      std::cerr << "qwen4_graph tree: slow propose " << ms << " ms, rows " << rows << ", position " << position
                << std::endl;
  }
  sub_timer.reset();
  sub_timer.emplace(tree_profile_, tree_seconds_[5]);

  TreeProposal proposal;
  if (!lattices.empty())
    proposal = BuildTreeProposal(lattices[0], 0, anchor, static_cast<size_t>(TreeDraftBudget()), sample_noise_key_,
                                 ledger_.Length());
  tree_distributions_ = std::move(proposal.distributions);
  SetTreeRows(anchor, proposal.tokens, proposal.parents, proposal.depths);
}

Qwen4GraphEngine::TreeProposal Qwen4GraphEngine::BuildTreeProposal(Dflash2Lattice& lattice, int slot, int32_t anchor,
                                                                   size_t budget, uint64_t noise_key, size_t position) {
  TreeProposal proposal;
  if (lattice.top_k == 0) return proposal;
  auto& [tokens, parents, depths, distributions, log_probs, scores] = proposal;
  const auto& cfg = model_.config_->model.dflash2;
  // Scores only fall along a path, so a budget of N nodes needs at most N depths and N candidates per frontier.
  const size_t depth_count = std::min(lattice.Steps(), budget);
  lattice.candidate_ids.resize(depth_count * lattice.top_k);
  lattice.scores.resize(depth_count * lattice.top_k * lattice.top_k);
  const size_t width = std::min(static_cast<size_t>(cfg.supertree_width), budget);
  const auto& sampling = sampled_draft_callbacks_[slot];
  const bool hybrid = cfg.sampled_proposal == Config::Model::Dflash2::SampledProposal::Lattice;
  if (hybrid && token_samplers_[slot] && sampling.target_distribution && sampling.uniform && sampling.draft_rng &&
      sampling.temperature > 0.0f) {
    SampleUbTreeProposal(lattice, anchor, budget, width, cfg.tree_depth_bonus, sampling.temperature, sampling.top_k,
                         sampling.top_p, sampling.draft_rng(), tokens, parents, depths, distributions,
                         cfg.tree_temperature, cfg.tree_tail_temperature);
  } else {
    const bool shared_noise = SharedNoiseActive(slot);
    if (shared_noise) {
      ApplyQwen4SharedNoise(lattice, noise_key, static_cast<int64_t>(position),
                            1.0f / (sampling.temperature * cfg.tree_noise_temperature),
                            cfg.tree_noise_weight / cfg.tree_noise_temperature);
    }
    BuildUbTreeProposal(lattice, anchor, budget, width, cfg.tree_depth_bonus, tokens, parents, depths,
                        shared_noise ? 1.0f : cfg.tree_temperature, &log_probs, &scores);
    if (tree_trims_rows_ && max_batch_ == 1) {  // a pass over several slots computes all its rows
      const size_t worthwhile =
          BestUbTreeBudget(log_probs, scores, static_cast<float>(active_rows_cost_milli_) / 1000.0f);
      TrimUbTreeProposal(std::max(worthwhile, static_cast<size_t>(active_rows_floor_ - 1)), tokens, parents, depths,
                         log_probs, scores);
    }
  }
  return proposal;
}

void Qwen4GraphEngine::DraftDspine2Tree(const uint8_t* features, size_t rows, int32_t anchor) {
  DraftDspine2(features, rows, anchor, /*propose=*/true, /*sampled=*/true);
  tree_distributions_.clear();  // a deterministic tree
  tree_nodes_ = std::min({model_.config_->model.dflash2.tree_budget, verify_rows_ - 1,
                          std::max(1, model_.config_->speculative.max_draft_tokens)});
  tree_tokens_.assign(static_cast<size_t>(verify_rows_), anchor);
  tree_on_device_ = true;
}

bool Qwen4GraphEngine::PrepDraftedTree() {
  if (!tree_result_.data())
    tree_result_ = PlaneHostBuffer(plane_, (1 + 2 * static_cast<size_t>(verify_rows_)) * sizeof(int32_t));
  Qwen4DraftedTree tree{};
  tree.tokens = reinterpret_cast<const int32_t*>(dspine2_->CandidateIds());
  tree.parents = reinterpret_cast<const int32_t*>(dspine2_->Parents());
  tree.log_probs = reinterpret_cast<const float*>(dspine2_->Scores());
  tree.nodes = tree_nodes_;
  tree.min_nodes = std::max(active_rows_floor_ - 1, 0);
  tree.row_cost = tree_trims_rows_ ? static_cast<float>(active_rows_cost_milli_) / 1000.0f : 0.0f;
  tree.result = reinterpret_cast<int32_t*>(tree_result_.data());
  if (SharedNoiseOnDevice()) {  // the kernel that samples needs the depths
    if (!device_tree_rows_.data()) device_tree_rows_ = PlaneBuffer(plane_, sizeof(Qwen4TreeRows), stream_);
    tree.device_rows = reinterpret_cast<Qwen4TreeRows*>(device_tree_rows_.data());
  }
  return PrepHostRows({.tokens = std::span<const int32_t>{tree_tokens_}.first(1), .drafted = &tree});
}

void Qwen4GraphEngine::TakeDraftedTree() {
  const auto* result = reinterpret_cast<const int32_t*>(tree_result_.data());
  if (result[0] < 0) throw std::runtime_error("qwen4_graph: the DSpine2 drafter proposed a node before its parent");
  tree_nodes_ = result[0];
  tree_tokens_.assign(result + 1, result + 1 + verify_rows_);
  tree_parents_.assign(result + 1 + verify_rows_, result + 1 + 2 * verify_rows_);
  tree_depths_.assign(static_cast<size_t>(verify_rows_), 0);
  for (size_t r = 1; r < tree_depths_.size(); ++r) tree_depths_[r] = tree_depths_[static_cast<size_t>(tree_parents_[r])] + 1;
  tree_on_device_ = false;
}

void Qwen4GraphEngine::ReadDraftedTree() {
  const Dspine2Drafter::Proposal proposal = dspine2_->ReadProposal();
  size_t nodes = static_cast<size_t>(tree_nodes_);
  if (tree_trims_rows_) {
    const auto log_probs = std::span<const float>{proposal.log_probs}.first(nodes);
    const size_t worthwhile =
        BestUbTreeBudget(log_probs, log_probs, static_cast<float>(active_rows_cost_milli_) / 1000.0f);
    nodes = std::min(nodes, std::max(worthwhile, static_cast<size_t>(active_rows_floor_ - 1)));
  }
  // The nodes come best first, so any number of them from the front is the best tree of that size.
  std::array<int32_t, kMaxVerifyRows> parents{-1}, depths{0};
  for (size_t i = 0; i < nodes; ++i) {
    const int32_t parent = proposal.parents[i];
    if (parent < 0 || static_cast<size_t>(parent) > i)
      throw std::runtime_error("qwen4_graph: the DSpine2 drafter proposed a node before its parent");
    parents[i + 1] = parent;
    depths[i + 1] = depths[static_cast<size_t>(parent)] + 1;
  }
  SetTreeRows(tree_tokens_.front(), std::span<const int32_t>{proposal.tokens}.first(nodes),
              std::span<const int32_t>{parents}.first(nodes + 1), std::span<const int32_t>{depths}.first(nodes + 1));
}

void Qwen4GraphEngine::SetTreeRows(int32_t anchor, std::span<const int32_t> tokens, std::span<const int32_t> parents,
                                   std::span<const int32_t> depths) {
  // Rows beyond the tree hang off the root with the anchor token; the walk never visits them.
  tree_on_device_ = false;
  tree_nodes_ = static_cast<int>(tokens.size());
  tree_tokens_.assign(static_cast<size_t>(verify_rows_), anchor);
  tree_parents_.assign(static_cast<size_t>(verify_rows_), 0);
  tree_depths_.assign(static_cast<size_t>(verify_rows_), 1);
  tree_parents_[0] = -1;
  tree_depths_[0] = 0;
  for (int i = 0; i < tree_nodes_; ++i) {
    tree_tokens_[static_cast<size_t>(i) + 1] = tokens[static_cast<size_t>(i)];
    tree_parents_[static_cast<size_t>(i) + 1] = parents[static_cast<size_t>(i) + 1];
    tree_depths_[static_cast<size_t>(i) + 1] = depths[static_cast<size_t>(i) + 1];
  }
}

void Qwen4GraphEngine::EnqueueNextTreeStep(const uint8_t* features, size_t rows, size_t position) {
  if (force_reject_) {
    // The test hook replaces every draft: the step verifies the root alone, next to its padding rows. The drafter never
    // runs, so it needs no features (prefill saves none for a sampled turn under the hook).
    tree_distributions_.clear();
    SetTreeRows(pending_, {}, {}, {});
  } else {
    DraftTreeSlot(features, rows, position, pending_);
  }
  EnqueueTreeStep();
}

// What WriteHostState(), MutedPrefillSlot(0, true) and two more writes would upload, each from its own pinned words. A
// synchronization per upload leaves the GPU idle for 20 to 40 us, so none happens here: prep_tree_staged synchronizes the
// stream before it returns, and the words are written again only for the next step.
void Qwen4GraphEngine::QueueStagedTreeState(int active_rows, void* parents_out) {
  const size_t parent_bytes = static_cast<size_t>(verify_rows_) * sizeof(int32_t);
  constexpr size_t kWords = 6;
  if (!staged_tree_state_.data()) staged_tree_state_ = PlaneHostBuffer(plane_, kWords * sizeof(int64_t) + parent_bytes);
  auto* words = reinterpret_cast<int64_t*>(staged_tree_state_.data());
  words[0] = pending_;
  words[1] = static_cast<int64_t>(ledger_.Length());
  words[2] = host_context_[0];
  words[3] = host_context_[1];
  words[4] = 1;  // ctl[3], see MutedPrefillSlot
  words[5] = active_rows;
  std::memcpy(words + kWords, tree_parents_.data(), parent_bytes);
  const auto upload = [&](void* to, const void* from, size_t bytes, const char* what) {
    plane_.Check(plane_.memcpy_h2d(to, from, bytes, stream_), what);
  };
  upload(ctl_slot(0), words, 2 * sizeof(int64_t), "write ctl");
  upload(ctx_commit_slot(0), words + 2, 2 * sizeof(int64_t), "commit the context");
  if (fold_) {
    slot_muted_[0] = false;
    upload(ctl_slot(0) + 3 * sizeof(int64_t), words + 4, sizeof(int64_t), "write ctl");
  }
  upload(ctl_slot(0) + QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD * sizeof(int64_t), words + 5, sizeof(int64_t), "write ctl");
  upload(parents_out, words + kWords, parent_bytes, "tree parents");
  if (deferral_active_) SetPendingStateUpdates(host_pending_updates_);
  host_state_ahead_ = false;
}
bool Qwen4GraphEngine::PrepTreeRows(int active_rows) {
  if (PrepHostRows({tree_tokens_, tree_parents_, tree_depths_, active_rows})) return true;
  if (!plane_.prep_tree_staged) throw std::runtime_error("qwen4_graph: the plane library cannot stage the rows of a tree");
  // The host gathers the rows of a staged PLE table, which takes synchronizations anyway.
  const int rows = verify_rows_;
  const RowInputs& in = inputs_[rows - 1];
  QueueStagedTreeState(active_rows, in.tree_parents);
  const std::vector<int64_t> tokens(tree_tokens_.begin(), tree_tokens_.end());
  plane_.Check(plane_.prep_tree_staged(stream_, params_dev_.data(), rows, tokens.data(), tree_parents_.data(),
                                       tree_depths_.data(), ctx_commit_.data(), ctx_a_.data(), 16, in.input_ids,
                                       in.position_ids, in.committed, past_pos_, in.ple,
                                       2 * static_cast<size_t>(ple_width_), ctl_.data()),
               "prepare the staged tree rows");
  if (in.inputs_embeds) plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, rows);
  return false;
}

void Qwen4GraphEngine::EnqueueTreeStep(bool device_rows) {
  const TreePhaseTimer timer{tree_profile_, tree_seconds_[1]};
  const int rows = verify_rows_;
  ledger_.RequireRoom(rows, "the next tree verify step");
  EnsureStoreKvCapacity(ledger_.Length() + static_cast<size_t>(rows) + 16);
  EnsureKvPhysicalCapacity(ledger_.Length() + static_cast<size_t>(rows) + 8);
  bool host_helped = false;
  device_tree_inflight_ = device_rows ? device_tree_sequence_ : 0;
  if (device_rows) {
    const HostRows prepared{.device = reinterpret_cast<const Qwen4TreeRows*>(device_tree_rows_.data())};
    if (!PrepHostRows(prepared))
      throw std::logic_error("qwen4_graph: the plane library cannot prepare the tree it built");
  } else {
    if (tree_on_device_ && !PrepDraftedTree()) ReadDraftedTree();
    if (!tree_on_device_) {
      // The rows after the tree are padding, which the kernels that read the active-row word skip.
      const int active_rows = tree_trims_rows_ ? std::min(std::max(tree_nodes_ + 1, 2), rows) : rows;
      host_helped = !PrepTreeRows(active_rows < rows ? active_rows : 0);
    }
    SubmitQueuedWork();  // the GPU is idle, or drafts
  }
  const int bank = ledger_.Bank();
  RunTarget(rows, bank);
  Direction& d = dirs_[rows - 1][bank];
  PublishHostRows(d, token_samplers_[0] ? tree_nodes_ + 1 : 0);
  last_hidden_ptr_ = d.hidden;
  slot_inflight_dirs_[0] = &d;
  slot_target_group_[0] = 0;
  tree_inflight_ = true;
  inflight_ = true;
  drafted_ahead_ = false;
  if (!host_helped) DraftTreeAhead();
}

void Qwen4GraphEngine::DraftTreeAhead() {
  const auto& cfg = model_.config_->model.dflash2;
  if (!plane_.walk_tree || !plane_.build_tree || !plane_.prep_tree_rows || !CanDraftAhead() ||
      verify_rows_ > QWEN4_PLANE_MAX_TREE_DRAFTS + 1 || cfg.selector_top_k > QWEN4_PLANE_MAX_TREE_TOP_K) {
    return;
  }
  const Direction& step = *slot_inflight_dirs_[0];
  if (!device_tree_pending_.data()) {
    device_tree_rows_ = PlaneBuffer(plane_, sizeof(Qwen4TreeRows), stream_);
    device_tree_pending_ = PlaneBuffer(plane_, 2 * sizeof(int64_t), stream_);
    device_tree_copies_ = PlaneHostBuffer(plane_, 2 * sizeof(Qwen4TreeRows));
  }
  auto* const next_rows = reinterpret_cast<Qwen4TreeRows*>(device_tree_rows_.data());
  auto* const pending = reinterpret_cast<int64_t*>(device_tree_pending_.data());
  Qwen4TreeRows host_rows{};
  if (device_tree_inflight_ == 0) {
    host_rows.nodes = tree_nodes_;
    std::copy(tree_tokens_.begin(), tree_tokens_.end(), host_rows.tokens);
    std::copy(tree_parents_.begin(), tree_parents_.end(), host_rows.parents);
    std::copy(tree_depths_.begin(), tree_depths_.end(), host_rows.depths);
  }
  const size_t rows = static_cast<size_t>(verify_rows_);
  const size_t feature_bytes = static_cast<size_t>(dflash_width_) * 2;
  const int64_t shape[2] = {static_cast<int64_t>(rows), static_cast<int64_t>(dflash_width_)};
  Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auxiliary.ort_tensor_ =
      OrtValue::CreateTensor(*memory_info_, step.auxiliary, rows * feature_bytes, std::span<const int64_t>(shape, 2),
                             ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  const Dflash2Drafter::Feed::SelectInputs select_inputs = [&](int32_t* destination, std::span<const int32_t> templates,
                                                               void* draft_features) {
    const Qwen4DraftStart draft = PrepareDraftStart(destination, templates, draft_features, step.auxiliary, rows);
    const bool from_host = device_tree_inflight_ == 0;
    plane_.Check(plane_.walk_tree(stream_, from_host ? &host_rows : nullptr, from_host ? nullptr : next_rows,
                                  step_tokens_, &draft, pending),
                 "follow the accepted path of a tree");
    draft_kv_rows_in_order_ = false;
  };
  Dflash2Drafter::Feed feed{};
  feed.request = const_cast<Request*>(SlotRequestKey(0));
  feed.aux_row_count = rows;
  feed.first_position = ledger_.Length();
  feed.draft_eligible = true;
  feed.wants_drafts = true;
  feed.select_inputs = &select_inputs;
  std::vector<std::vector<int32_t>> drafts;
  if (!dflash_->Propose(auxiliary, {&feed, 1}, drafts, nullptr, nullptr, /*device_selection=*/true))
    throw std::runtime_error("UBTree decode could not ingest the committed target features");

  Qwen4TreeBuild build{};
  build.top_k = cfg.selector_top_k;
  build.budget = TreeDraftBudget();
  build.depth = std::min(static_cast<int>(dflash_->CandidateIds().GetElementCount() / static_cast<size_t>(build.top_k)),
                         build.budget);
  build.width = std::min(cfg.supertree_width, build.budget);
  build.rows = verify_rows_;
  build.floor_rows = active_rows_floor_;
  build.depth_bonus = cfg.tree_depth_bonus;
  build.temperature = cfg.tree_temperature;
  if (token_samplers_[0]) {
    build.temperature = 1.0f;
    build.noise_key = sample_noise_key_;
    build.root_position = static_cast<int64_t>(ledger_.Length());
    build.edge_scale = 1.0f / (sampled_draft_callbacks_[0].temperature * cfg.tree_noise_temperature);
    build.noise_scale = cfg.tree_noise_weight / cfg.tree_noise_temperature;
  }
  build.row_cost = tree_trims_rows_ ? static_cast<float>(active_rows_cost_milli_) / 1000.0f : -1.0f;
  auto* const copies = reinterpret_cast<Qwen4TreeRows*>(device_tree_copies_.data());
  ++device_tree_sequence_;
  plane_.Check(plane_.build_tree(stream_, &build, dflash_->CandidateIds().GetRawData(), dflash_->Scores().GetRawData(),
                                 pending, device_tree_sequence_, next_rows, copies + device_tree_sequence_ % 2),
               "build the next tree");
  drafted_ahead_ = true;
}

void Qwen4GraphEngine::ReadDeviceTreeRows() {
  const Qwen4TreeRows& tree =
      reinterpret_cast<const Qwen4TreeRows*>(device_tree_copies_.data())[device_tree_inflight_ % 2];
  const size_t rows = static_cast<size_t>(verify_rows_);
  tree_nodes_ = tree.nodes;
  tree_tokens_.assign(tree.tokens, tree.tokens + rows);
  tree_parents_.assign(tree.parents, tree.parents + rows);
  tree_depths_.assign(tree.depths, tree.depths + rows);
  bool valid = tree.sequence == device_tree_inflight_ && tree_nodes_ >= 0 && tree_nodes_ < verify_rows_ &&
               tree_parents_[0] == -1;
  for (int row = 1; valid && row < verify_rows_; ++row) valid = tree_parents_[row] >= 0 && tree_parents_[row] < row;
  if (!valid) throw std::runtime_error("qwen4_graph: the device returned a malformed draft tree");
}

Qwen4CycleRecord Qwen4GraphEngine::WaitTreeStep() {
  const TreePhaseTimer timer{tree_profile_, tree_seconds_[2]};
  const int64_t* argmax_rows = WaitHostRows();
  if (device_tree_inflight_ != 0) ReadDeviceTreeRows();
  if (tree_on_device_) TakeDraftedTree();
  tree_rows_ += static_cast<uint64_t>(tree_trims_rows_ ? std::min(std::max(tree_nodes_ + 1, 2), verify_rows_) : verify_rows_);
  const bool sampled = static_cast<bool>(token_samplers_[0]);
  const bool hybrid = sampled && !tree_distributions_.empty();
  const bool on_device = !sampled || sampled_on_device_;
  const bool shared_noise = SharedNoiseActive();
  const auto verify_node = [&](int row, std::span<const int> children, int& child) {
    if (hybrid) return HybridTreeNodeStep(0, HostRowLogits(row), tree_tokens_, tree_distributions_, children, child);
    const int32_t token = on_device      ? static_cast<int32_t>(argmax_rows[row])
                          : shared_noise ? SampleWithSharedNoise(row)
                                         : token_samplers_[0](HostRowLogits(row));
    if (token < 0) throw std::runtime_error("qwen4_graph: a row of a verify step has no next token");
    const auto found = std::find_if(children.begin(), children.end(),
                                    [&](int c) { return tree_tokens_[static_cast<size_t>(c)] == token; });
    child = found == children.end() ? -1 : static_cast<int>(found - children.begin());
    return token;
  };
  // Padding rows are not part of the tree.
  const auto walk = WalkQwen4Tree(std::span<const int32_t>{tree_parents_}.first(static_cast<size_t>(tree_nodes_) + 1),
                                  tree_token_budget_, verify_node, sampled_draft_callbacks_[0].is_stop);
  tree_path_ = walk.path;
  tree_path_complete_ = !walk.verification.ends_on_draft;
  const int accepted = static_cast<int>(tree_path_.size()) - 1;
  std::array<int64_t, 8> preds{};
  std::copy(walk.tokens.begin(), walk.tokens.end(), preds.begin());
  const size_t step = static_cast<size_t>(accepted) + 1;
  const int64_t new_pending = preds[static_cast<size_t>(accepted)];
  std::vector<int32_t> committed;
  for (const int32_t row : tree_path_) committed.push_back(tree_tokens_[static_cast<size_t>(row)]);
  CommitHostTokens(committed);
  tree_inflight_ = false;
  ++tree_steps_;
  tree_accepted_ += static_cast<uint64_t>(accepted);

  Qwen4CycleRecord record;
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
  record.proposed_count = tree_nodes_;
  record.draft_forward_count = force_reject_ ? 0 : 1;
  record.draft_forward_shared = false;
  record.new_pending = new_pending;
  record.new_length = static_cast<int64_t>(ledger_.Length() + step);
  record.target_forward_group = 0;
  record.tree = walk.verification;
  return record;
}

Qwen4TreeWalk WalkQwen4Tree(std::span<const int32_t> parents, size_t max_tokens, const Qwen4TreeNodeVerifier& verify_node,
                            const std::function<bool(int32_t)>& is_stop) {
  Qwen4TreeWalk walk;
  auto& verification = walk.verification;
  if (parents.empty() || max_tokens == 0)
    throw std::invalid_argument("qwen4_graph: a tree walk needs a root and at least one token to produce");
  max_tokens = std::min(max_tokens, verification.examined.size());
  std::vector<int> children;
  int examined = 0;
  int row = 0;
  while (true) {
    walk.path.push_back(row);
    children.clear();
    for (size_t c = static_cast<size_t>(row) + 1; c < parents.size(); ++c) {
      if (parents[c] == row) children.push_back(static_cast<int>(c));
    }
    int accepted = -1;
    const int32_t token = verify_node(row, children, accepted);
    // Siblings are examined in row order until one is confirmed, as in the Engine's tree verification.
    examined += accepted < 0 ? static_cast<int>(children.size()) : accepted + 1;
    verification.examined[walk.tokens.size()] = examined;
    walk.tokens.push_back(token);
    if (accepted < 0 || walk.tokens.size() == max_tokens || (is_stop && is_stop(token))) {
      verification.ends_on_draft = accepted >= 0;
      verification.ends_past_leaf = children.empty();
      return walk;
    }
    row = children[static_cast<size_t>(accepted)];
  }
}

int32_t Qwen4GraphEngine::SampleWithSharedNoise(int row) {
  return SampleWithSharedNoise(0, HostRowLogits(row), sample_noise_key_,
                               static_cast<int64_t>(ledger_.Length()) + tree_depths_[static_cast<size_t>(row)] + 1);
}

int32_t Qwen4GraphEngine::SampleWithSharedNoise(int slot, const LogitsRow& logits, uint64_t key, int64_t position) {
  std::vector<int32_t> ids;
  std::vector<float> probs;
  sampled_draft_callbacks_[slot].target_distribution(logits, ids, probs);
  const uint64_t position_key = Qwen4PositionNoiseKey(key, position);
  int32_t token = -1;
  float best = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!(probs[i] > 0.0f)) continue;
    const float score = std::log(probs[i]) + Qwen4GumbelNoise(position_key, ids[i]);
    if (score > best || (score == best && ids[i] < token)) {
      best = score;
      token = ids[i];
    }
  }
  return token;
}

int32_t Qwen4GraphEngine::HybridTreeNodeStep(int slot, const LogitsRow& logits, std::span<const int32_t> tree_tokens,
                                             std::span<const TargetTokenSelection> distributions,
                                             std::span<const int> children, int& child) {
  const auto& sampling = sampled_draft_callbacks_[slot];
  std::vector<int32_t> ids;
  std::vector<float> probs;
  sampling.target_distribution(logits, ids, probs);
  std::vector<int32_t> tokens;
  std::vector<const TargetTokenSelection*> proposals;
  for (const int c : children) {
    tokens.push_back(tree_tokens[static_cast<size_t>(c)]);
    proposals.push_back(&distributions[static_cast<size_t>(c) - 1]);
  }
  return VerifyTreeNodeChildren(ids, probs, tokens, proposals, sampling.uniform, child);
}

void Qwen4GraphEngine::CommitTreePath(int source_bank, size_t committed_length, bool with_features) {
  CommitTreePath(source_bank, 0, committed_length, tree_path_, with_features);
}

void Qwen4GraphEngine::CommitTreePath(int source_bank, int slot, size_t committed_length,
                                      std::span<const int32_t> path, bool with_features) {
  const TreePhaseTimer timer{tree_profile_, tree_seconds_[3]};
  const int kept = static_cast<int>(path.size());
  const int bank = source_bank % 2;
  // A path that follows the first rows already lies where the gather would put it.
  bool in_place = true;
  for (int i = 0; i < kept; ++i) in_place = in_place && path[i] == i;
  if (!in_place) {
    std::vector<Qwen4TreeRowsDesc> descs = tree_capture_descs_[bank][slot];
    for (const auto& [name, tensor] : store_) {
      if (HasPrefix(name, "past_key_values.")) descs.push_back(TreeKvRows(name, *tensor, slot));
    }
    if (d_dflash_step_aux_.data()) {  // the last descriptor
      Qwen4TreeRowsDesc d{};
      d.base = max_batch_ == 1 ? d_dflash_step_aux_slot(slot)
                               : d_dflash_step_aux_.data() + batch_trees_[slot].step_row * dflash_width_ * 2;
      d.row_stride = d.row_bytes = static_cast<uint64_t>(dflash_width_) * 2;
      d.set_count = 1;
      descs.push_back(d);
    }
    // They only change when the KV caches move.
    const size_t bytes = descs.size() * sizeof(Qwen4TreeRowsDesc);
    std::vector<Qwen4TreeRowsDesc>& uploaded = tree_rows_descs_[bank][slot];
    if (uploaded.size() != descs.size() || std::memcmp(uploaded.data(), descs.data(), bytes) != 0) {
      auto* staging = reinterpret_cast<uint8_t*>(tree_desc_host_.data()) + tree_desc_stride_ * slot;
      std::memcpy(staging, descs.data(), bytes);
      plane_.Check(plane_.memcpy_h2d(tree_rows_descs_dev_[bank][slot].data(), staging, bytes, stream_),
                   "tree gather descriptors");
      uploaded = std::move(descs);
    }
    const size_t count = uploaded.size() - (d_dflash_step_aux_.data() && !with_features ? 1 : 0);
    plane_.Check(plane_.tree_gather_rows(stream_, tree_rows_descs_dev_[bank][slot].data(), static_cast<int>(count),
                                         path.data(), kept, static_cast<int64_t>(committed_length)),
                 "compact the accepted tree path");
  }
  plane_.Check(plane_.tree_pool_index_keys(stream_, tree_pool_descs_dev_[bank][slot].data(), tree_pool_count_, kept),
               "pool the QSA index blocks of the accepted path");
}

void Qwen4GraphEngine::BeginBatchTreeSlot(int slot) {
  auto& tree = batch_trees_[slot];
  tree.feature_rows = 0;
  tree.noise_key = 0;
  tree.token_budget = kMaxVerifyRows;
  if (SharedNoiseActive(slot)) {
    const auto& uniform = sampled_draft_callbacks_[slot].uniform;
    for (int i = 0; i < 4; ++i)
      tree.noise_key = (tree.noise_key << 16) | static_cast<uint64_t>(uniform() * 65536.0f);
  }
  plane_.Check(plane_.memcpy_d2h(stage_host_, ctx_commit_slot(slot), 2 * sizeof(int64_t), stream_),
               "read the tree slot's prompt context");
  SyncStream();
  tree.context = {stage_host_[0], stage_host_[1]};
  const auto chunk = slot_dflash_prompt_[slot].TakeSavedChunk();
  if (chunk) {
    tree.prompt_features = true;
    tree.feature_rows = chunk->rows;
    tree.feature_position = chunk->position;
  } else if (!force_reject_ && (!token_samplers_[slot] || sampled_draft_callbacks_[slot])) {
    throw std::runtime_error("qwen4_graph: UBTree decode lacks slot prompt features");
  }
}

void Qwen4GraphEngine::DraftBatchTrees(std::span<const size_t> active_slots) {
  for (const size_t s : active_slots) {
    auto& tree = batch_trees_[s];
    tree.distributions.clear();
    tree.drafted = false;
    tree.rows.nodes = 0;
    std::fill_n(tree.rows.tokens, kMaxVerifyRows, slot_pending_[s]);
    std::fill_n(tree.rows.parents, kMaxVerifyRows, 0);
    std::fill_n(tree.rows.depths, kMaxVerifyRows, 1);
    tree.rows.parents[0] = -1;
    tree.rows.depths[0] = 0;
  }
  if (force_reject_) return;
  std::array<TreeProposal, kMaxBatch> proposals;
  // Prompt fragments and accepted decode features live in different fixed-stride buffers.
  for (const bool prompt : {true, false}) {
    const size_t stride = prompt ? dflash_prompt_slot_rows_ : static_cast<size_t>(verify_rows_);
    std::vector<Dflash2Drafter::Feed> feeds;
    std::vector<int> slots;
    for (const size_t s : active_slots) {
      auto& tree = batch_trees_[s];
      if (token_samplers_[s] && !sampled_draft_callbacks_[s]) continue;  // guided turn: root only
      if (tree.prompt_features != prompt) continue;
      if (tree.feature_rows == 0)
        throw std::logic_error("qwen4_graph: UBTree slot lacks committed features for drafting");
      Dflash2Drafter::Feed feed{};
      feed.request = const_cast<Request*>(SlotRequestKey(static_cast<int>(s)));
      feed.aux_row_begin = prompt ? s * stride : tree.step_row;
      feed.aux_row_count = tree.feature_rows;
      feed.first_position = tree.feature_position;
      feed.anchor_token = slot_pending_[s];
      feed.draft_eligible = true;
      feed.wants_drafts = true;
      feed.wants_lattice = true;
      feeds.push_back(feed);
      slots.push_back(static_cast<int>(s));
    }
    if (feeds.empty()) continue;
    const size_t total_rows = stride * static_cast<size_t>(max_batch_);
    const int64_t shape[2] = {static_cast<int64_t>(total_rows), static_cast<int64_t>(dflash_width_)};
    Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    auxiliary.ort_tensor_ = OrtValue::CreateTensor(
        *memory_info_, prompt ? d_dflash_prompt_.data() : d_dflash_step_aux_.data(), total_rows * dflash_width_ * 2,
        std::span<const int64_t>(shape, 2), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    std::vector<std::vector<int32_t>> drafts;
    std::vector<Dflash2Lattice> lattices;
    if (!dflash_->Propose(auxiliary, feeds, drafts, nullptr, &lattices, /*device_selection=*/false))
      throw std::runtime_error("qwen4_graph: UBTree could not ingest batched target features");
    for (size_t i = 0; i < slots.size(); ++i) {
      const int s = slots[i];
      auto& tree = batch_trees_[s];
      const int most_rows = tree_shares_rows_ ? verify_rows_ : tree.rows_per_slot;
      const size_t budget = static_cast<size_t>(std::min(TreeDraftBudget(), most_rows - 1));
      proposals[s] = BuildTreeProposal(lattices.at(i), s, slot_pending_[s], budget, tree.noise_key,
                                       slot_ledgers_[s].Length());
      tree.feature_rows = 0;
      tree.drafted = true;
    }
  }
  if (tree_shares_rows_) ShareTreeRows(active_slots, proposals);
  for (const size_t s : active_slots) {
    auto& tree = batch_trees_[s];
    auto& proposal = proposals[s];
    tree.rows.nodes = static_cast<int32_t>(proposal.tokens.size());
    std::copy(proposal.tokens.begin(), proposal.tokens.end(), tree.rows.tokens + 1);
    if (tree.rows.nodes > 0) {
      std::copy(proposal.parents.begin(), proposal.parents.end(), tree.rows.parents);
      std::copy(proposal.depths.begin(), proposal.depths.end(), tree.rows.depths);
    }
    tree.distributions = std::move(proposal.distributions);
  }
}

void Qwen4GraphEngine::ShareTreeRows(std::span<const size_t> active_slots, std::array<TreeProposal, kMaxBatch>& proposals) {
  std::vector<size_t> slots(active_slots.begin(), active_slots.end());
  std::sort(slots.begin(), slots.end());
  for (size_t begin = 0, end = 0; begin < slots.size(); begin = end) {
    // A target pass covers neighboring slots.
    int spare = 0;
    std::vector<std::vector<float>> scores;
    for (end = begin; end < slots.size() && slots[end] == slots[begin] + (end - begin); ++end) {
      spare += batch_trees_[slots[end]].rows_per_slot - 1;
      scores.push_back(proposals[slots[end]].scores);
    }
    const auto kept = ShareUbTreeNodes(scores, static_cast<size_t>(spare));
    for (size_t i = 0; i < kept.size(); ++i) {
      auto& proposal = proposals[slots[begin + i]];
      TrimUbTreeProposal(kept[i], proposal.tokens, proposal.parents, proposal.depths, proposal.log_probs, proposal.scores);
      batch_trees_[slots[begin + i]].rows_per_slot = static_cast<int>(kept[i]) + 1;
      spare -= static_cast<int>(kept[i]);
    }
    // Trees with fewer nodes than the pass has rows for: the shape of a pass is fixed, so the other rows are padding.
    int offset = 0;
    for (size_t i = begin; i < end; ++i) {
      auto& tree = batch_trees_[slots[i]];
      const int padding = std::min(spare, verify_rows_ - tree.rows_per_slot);
      tree.rows_per_slot += padding;
      spare -= padding;
      tree.row_offset = offset;
      offset += tree.rows_per_slot;
    }
  }
}

void Qwen4GraphEngine::SetRowLayout(RowInputs& in, int first, int end) {
  const int batch = end - first;
  std::vector<int32_t> layout(static_cast<size_t>(3 * batch + 1));
  for (int i = 0; i < batch; ++i) {
    const int rows = batch_trees_[first + i].rows_per_slot;
    layout[i + 1] = layout[i] + rows;
    layout[batch + 1 + i] = rows - 1;
    layout[2 * batch + 1 + i] = rows;
  }
  if (layout == in.uploaded_layout) return;
  const int count = static_cast<int>(layout.size());
  plane_.Check(plane_.store_words ? plane_.store_words(stream_, in.row_layout, layout.data(), count)
                                  : plane_.memcpy_h2d(in.row_layout, layout.data(), layout.size() * sizeof(int32_t), stream_),
               "set the rows of the tree slots");
  in.uploaded_layout = std::move(layout);
}

void Qwen4GraphEngine::EnqueueBatchTrees(std::span<const size_t> active_slots) {
  std::array<bool, kMaxBatch> active{};
  size_t max_needed_pos = 0;
  for (const size_t s : active_slots) {
    if (s >= static_cast<size_t>(max_batch_) || active[s])
      throw std::invalid_argument("qwen4_graph: invalid or duplicate active tree slot");
    active[s] = true;
    slot_ledgers_[s].RequireRoom(verify_rows_, "the next tree verify step");
    max_needed_pos = std::max(max_needed_pos, slot_ledgers_[s].Length() + static_cast<size_t>(verify_rows_) + 16);
  }
  EnsureStoreKvCapacity(max_needed_pos);
  for (const size_t s : active_slots)
    EnsureSlotKvPhysicalCapacity(static_cast<int>(s), slot_ledgers_[s].Length() + static_cast<size_t>(verify_rows_) + 16);
  std::array<int, kMaxBatch> interval_end{};
  for (int s = max_batch_ - 1; s >= 0; --s) {
    if (active[s]) interval_end[s] = s + 1 < max_batch_ && active[s + 1] ? interval_end[s + 1] : s + 1;
  }
  for (int first = 0; first < max_batch_; first = active[first] ? interval_end[first] : first + 1) {
    for (int s = first; s < interval_end[first]; ++s) {
      batch_trees_[s].rows_per_slot = BatchVerifyRows(interval_end[first] - first);
      batch_trees_[s].row_offset = (s - first) * batch_trees_[s].rows_per_slot;
    }
  }
  DraftBatchTrees(active_slots);
  // A pass packs the features of its slots, so a narrow one can write over rows a waiting slot left there. Move those to the
  // slot's own rows, last slot first: they never lie past them.
  const size_t feature_bytes = static_cast<size_t>(dflash_width_) * 2;
  for (int s = max_batch_ - 1; s >= 0; --s) {
    auto& tree = batch_trees_[s];
    const size_t own_row = static_cast<size_t>(s) * verify_rows_;
    if (active[s] || tree.prompt_features || tree.feature_rows == 0 || tree.step_row == own_row) continue;
    plane_.Check(plane_.memcpy_d2d(d_dflash_step_aux_.data() + own_row * feature_bytes,
                                   d_dflash_step_aux_.data() + tree.step_row * feature_bytes,
                                   tree.feature_rows * feature_bytes, stream_),
                 "keep the features of a waiting tree slot");
    tree.step_row = own_row;
  }
  if (!batch_tree_results_.data())
    batch_tree_results_ = PlaneHostBuffer(plane_, max_batch_ * (verify_rows_ + 2) * sizeof(int64_t));
  for (int first = 0; first < max_batch_;) {
    if (!active[first]) {
      ++first;
      continue;
    }
    const int end = interval_end[first];
    const int batch = end - first;
    const int pass_rows = batch * BatchVerifyRows(batch);
    RowInputs& in = batch == 1 ? inputs_[pass_rows - 1] : batch_inputs_[batch - 1];
    if (batch > 1) SetRowLayout(in, first, end);
    for (int s = first; s < end; ++s) {
      auto& tree = batch_trees_[s];
      auto& ledger = slot_ledgers_[s];
      if (ledger.Bank() != bank_phase_) {
        for (const auto& [name, dst] : banks_[bank_phase_].tensors) {
          const size_t bytes = bank_slot_bytes_.at(name);
          plane_.Check(plane_.memcpy_d2d(dst->ptr + s * bytes, banks_[ledger.Bank()].tensors.at(name)->ptr + s * bytes,
                                         bytes, stream_),
                       "realign the tree slot's state bank");
        }
        if (DefersTreeSlots()) {  // a pass reads the pending updates of the other bank
          for (const auto& [name, bytes] : su_slot_bytes_) {
            if (!state_update_alternate_tensors_.count(name)) continue;
            plane_.Check(plane_.memcpy_d2d(StateUpdateTensor(name, bank_phase_ ^ 1).ptr + s * bytes,
                                           StateUpdateTensor(name, bank_phase_).ptr + s * bytes, bytes, stream_),
                         "realign the tree slot's pending updates");
          }
        }
        ledger.SetBank(bank_phase_);
      }
      const int rows = tree.rows_per_slot;
      const int row_offset = tree.row_offset;
      tree.step_row = static_cast<size_t>(first * verify_rows_ + row_offset);
      Qwen4TreeStep step{};
      step.length = static_cast<int64_t>(ledger.Length());
      std::copy(tree.context.begin(), tree.context.end(), step.context);
      step.rows = rows;
      std::copy_n(tree.rows.tokens, rows, step.tokens);
      std::copy_n(tree.rows.parents, rows, step.parents);
      std::copy_n(tree.rows.depths, rows, step.depths);
      Qwen4TreeStepBuffers buffers{};
      buffers.state = reinterpret_cast<int64_t*>(ctl_slot(s));
      buffers.ctx_commit = reinterpret_cast<int64_t*>(ctx_commit_slot(s));
      buffers.ctx_out = reinterpret_cast<int64_t*>(ctx_a_slot(s));
      buffers.input_ids = reinterpret_cast<int64_t*>(in.input_ids) + row_offset;
      buffers.position_ids = reinterpret_cast<int64_t*>(in.position_ids) + row_offset;
      buffers.tree_parents = reinterpret_cast<int32_t*>(in.tree_parents) + row_offset;
      buffers.committed = reinterpret_cast<int32_t*>(in.committed) + (s - first);
      buffers.past_pos = reinterpret_cast<int64_t*>(past_pos_slot(s));
      buffers.ple_out = in.ple + static_cast<size_t>(row_offset) * ple_width_ * 2;
      plane_.Check(plane_.prep_tree(stream_, params_dev_.data(), &step, &buffers), "prepare the batched tree rows");
    }
    if (in.inputs_embeds)
      plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, pass_rows);
    Direction& d = BatchDirection(first, batch, bank_phase_);
    RunTarget(d, nullptr, Qwen4FirstSlots(static_cast<size_t>(batch)) << first);
    if (log_live_batch_runs_ && g_log.enabled) {
      Log("qwen4_graph") << "live target run: first_slot=" << first << " slots=" << batch
                         << " active_mask=" << (Qwen4FirstSlots(static_cast<size_t>(batch)) << first)
                         << " status_count=" << d.status_count << " single_slot_status_count=" << status_count_
                         << std::endl;
    }
    const auto logits_type = model_.session_info_.GetOutputDataType("logits");
    SamplePassOnDevice(d, first, end);
    const size_t logits_row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(logits_type);
    for (int s = first; s < end; ++s) {
      auto& tree = batch_trees_[s];
      const size_t row_offset = static_cast<size_t>(tree.row_offset);
      if (token_samplers_[s] && !tree.sampled_on_device) {
        plane_.Check(plane_.memcpy_d2d(sampled_logits_device_[s].data(), d.logits + row_offset * logits_row_bytes,
                                       static_cast<size_t>(tree.rows.nodes + 1) * logits_row_bytes, stream_),
                     "save tree slot logits");
      }
      auto* out = batch_tree_results_.data() + s * (verify_rows_ + 2);
      const auto* tokens =
          reinterpret_cast<const int64_t*>(tree.sampled_on_device ? sampled_rows_.data() : d.tokens) + row_offset;
      plane_.Check(plane_.publish_tree(stream_, d.status, static_cast<int>(d.status_count),
                                       ctl_slot(s), tokens, tree.rows_per_slot, out, ++tree.sequence),
                   "publish the tree slot result");
      slot_inflight_dirs_[s] = &d;
      slot_target_group_[s] = static_cast<size_t>(first);
    }
    last_hidden_ptr_ = d.hidden;
    first = end;
  }
  inflight_ = true;
}

Qwen4CycleRecord Qwen4GraphEngine::WaitBatchTree(int slot) {
  auto& tree = batch_trees_[slot];
  const int64_t* out = batch_tree_results_.data() + slot * (verify_rows_ + 2);
  WaitForSequence(out, tree.sequence, slot);
  if (out[1] != 0) {
    CheckDeviceStatus("tree decode", slot_inflight_dirs_[slot]);
    throw std::runtime_error("qwen4_graph: tree slot device error bits " + std::to_string(out[1]));
  }
  const bool sampled = static_cast<bool>(token_samplers_[slot]);
  const auto& callbacks = sampled_draft_callbacks_[slot];
  const int64_t position = static_cast<int64_t>(slot_ledgers_[slot].Length());
  const auto type = model_.session_info_.GetOutputDataType("logits");
  const size_t row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(type);
  const uint8_t* logits = sampled && !tree.sampled_on_device ? CopyLogitsRowsToHost(sampled_logits_device_[slot].data(), tree.rows.nodes + 1,
                                                         row_bytes, "read tree slot logits")
                                  : nullptr;
  const auto verify_node = [&](int row, std::span<const int> children, int& child) {
    int32_t token;
    if (sampled && !tree.sampled_on_device) {
      auto& converted = sampling_logits_[slot];
      ConvertLogitsRow(logits + static_cast<size_t>(row) * row_bytes, type, converted);
      if (!tree.distributions.empty())
        return HybridTreeNodeStep(slot, converted, tree.rows.tokens, tree.distributions, children, child);
      token = SharedNoiseActive(slot)
                  ? SampleWithSharedNoise(slot, converted, tree.noise_key, position + tree.rows.depths[row] + 1)
                  : token_samplers_[slot](converted);
    } else {
      token = static_cast<int32_t>(out[2 + row]);
    }
    if (token < 0 && (!sampled || callbacks || token != kQwen4GuidanceDeadEnd))
      throw std::runtime_error("qwen4_graph: a row of a batched tree has no next token");
    const auto found = std::find_if(children.begin(), children.end(),
                                    [&](int c) { return tree.rows.tokens[c] == token; });
    child = found == children.end() ? -1 : static_cast<int>(found - children.begin());
    return token;
  };
  auto walk = WalkQwen4Tree(std::span{tree.rows.parents}.first(static_cast<size_t>(tree.rows.nodes) + 1),
                            tree.token_budget, verify_node, callbacks.is_stop);
  tree.path = std::move(walk.path);
  for (const int row : tree.path) tree.context = {tree.context[1], tree.rows.tokens[row]};
  std::array<int64_t, kMaxVerifyRows> preds{};
  std::copy(walk.tokens.begin(), walk.tokens.end(), preds.begin());
  const int accepted = static_cast<int>(tree.path.size()) - 1;
  return Qwen4CycleRecord{.pred0 = preds[0], .pred1 = preds[1], .pred2 = preds[2], .pred3 = preds[3], .pred4 = preds[4], .pred5 = preds[5], .pred6 = preds[6], .pred7 = preds[7], .accepted = accepted > 0, .accepted_count = accepted, .proposed_count = tree.rows.nodes, .draft_forward_count = tree.drafted ? 1 : 0, .target_forward_group = slot_target_group_[slot], .new_pending = preds[accepted] == kQwen4GuidanceDeadEnd ? out[2] : preds[accepted], .new_length = position + static_cast<int64_t>(tree.path.size()), .tree = walk.verification};
}

}  // namespace Generators
