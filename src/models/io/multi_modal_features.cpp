// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "generator/generators.h"
#include "models/model.h"
#include "models/io/multi_modal_features.h"

#include <algorithm>

namespace Generators {

namespace {

// Computes a zero-element shape matching declared_shape by preserving static leading dimensions
// and zeroing a dynamic axis (e.g. [-1, 4, 16] -> [0, 4, 16], [1, -1, 16] -> [1, 0, 16],
// [-1, 16] -> [0, 16]).
std::vector<int64_t> MakeEmptyFeatureShape(const std::vector<int64_t>& declared_shape,
                                           bool include_batch_dim,
                                           int64_t batch_size,
                                           int64_t feature_width) {
  if (declared_shape.size() == 3 && include_batch_dim) {
    if (declared_shape[0] <= 0 && declared_shape[1] > 0) {
      return {0, declared_shape[1], feature_width};
    }
    if (declared_shape[0] > 0 && declared_shape[1] <= 0) {
      return {declared_shape[0], 0, feature_width};
    }
    return {batch_size, 0, feature_width};
  }
  return {0, feature_width};
}

}  // namespace

MultiModalFeatures::MultiModalFeatures(State& state, MultiModalFeatures::Mode mode, const std::string& name,
                                       int64_t batch_size, int64_t num_feature_tokens)
    : state_{state},
      declared_shape_{mode == MultiModalFeatures::Mode::Input
                          ? model_.session_info_.GetInputShape(name)
                          : model_.session_info_.GetOutputShape(name)},
      type_{mode == MultiModalFeatures::Mode::Input
                ? model_.session_info_.GetInputDataType(name)
                : model_.session_info_.GetOutputDataType(name)},
      mode_{mode},
      name_{name} {
  const auto dims = declared_shape_.size();
  const auto feature_width =
      !declared_shape_.empty() && declared_shape_.back() > 0 ? declared_shape_.back() : model_.config_->model.decoder.hidden_size;

  // If the model expects 3 dimensions, add a batch dimension
  // batch_size < 0 signals "skip batch dim even if model has 3D output". A batch of 0 (a prompt
  // without images) keeps the dimension so the empty tensor still has the rank the model expects.
  const bool include_batch_dim = dims == 3 && batch_size >= 0;
  if (num_feature_tokens == 0 || (include_batch_dim && batch_size == 0)) {
    shape_ = MakeEmptyFeatureShape(declared_shape_, include_batch_dim, batch_size, feature_width);
  } else {
    if (include_batch_dim) {
      shape_.push_back(batch_size);
    }
    shape_.push_back(num_feature_tokens);
    shape_.push_back(feature_width);
  }

  // There are four cases for MultiModalFeatures:
  // 1) Created as an output for vision or speech model (num_feature_tokens > 0)
  //    The tensor will be pre-allocated to store the output.
  //    It will be transferred to an input for the embedding model.
  // 2) Created as an output for vision or speech model (num_feature_tokens = 0)
  //    The tensor will be pre-allocated to store the empty output.
  //    It will be transferred to an input for the embedding model.
  // 3) Created as an input for embedding model (num_feature_tokens > 0)
  //    The tensor does not need to be pre-allocated because it will be created during (1).
  // 4) Created as an input for embedding model (num_feature_tokens = 0)
  //    The tensor does not need to be pre-allocated because it will be created during (2).
  if (mode == MultiModalFeatures::Mode::Output) {
    // Written by the encoder session, so it lives on that session's device, not the decoder's
    // (see SessionCanAccess).
    features_ = OrtValue::CreateTensor(state_.p_session_device_->GetAllocator(), shape_, type_);
  }
}

void MultiModalFeatures::Add() {
  if (mode_ == MultiModalFeatures::Mode::Input) {
    // In case the features are an input to a model, they are added
    // as a nullptr to reserve a slot in the inputs. The features
    // input will be overwritten when ReuseFeaturesBuffer is invoked.
    index_ = state_.inputs_.size();
    state_.inputs_.push_back(nullptr);
    state_.input_names_.push_back(name_.c_str());
  } else {
    index_ = state_.outputs_.size();
    state_.outputs_.push_back(features_.get());
    state_.output_names_.push_back(name_.c_str());
  }
}

void MultiModalFeatures::Update(bool is_prompt) {
  // Initialize empty features tensor for after-prompt input scenarios
  // num_feature_tokens will be 0 when no image is provided
  if (!is_prompt && std::all_of(shape_.begin(), shape_.end(), [](int64_t dim) { return dim > 0; })) {
    const bool include_batch_dim = shape_.size() == 3;
    const int64_t batch_size = include_batch_dim ? shape_[0] : -1;
    shape_ = MakeEmptyFeatureShape(declared_shape_, include_batch_dim, batch_size, shape_.back());
    features_ = OrtValue::CreateTensor(state_.p_session_device_inputs_->GetAllocator(), shape_, type_);
    state_.inputs_[index_] = features_.get();
  }
}

void MultiModalFeatures::ReuseFeaturesBuffer(MultiModalFeatures& other) {
  if (mode_ == MultiModalFeatures::Mode::Output || other.mode_ == MultiModalFeatures::Mode::Input) {
    throw std::runtime_error("Incorrect usage of the MultiModalFeatures inputs and outputs.");
  }

  auto& producer_device = *other.state_.p_session_device_;
  auto& consumer_device = *state_.p_session_device_inputs_;

  if (SessionCanAccess(*state_.p_session_device_, producer_device)) {
    // Share the output MultiModalFeatures OrtValue* from other with the input MultiModalFeatures for this.
    features_ = std::move(other.features_);
    state_.inputs_[index_] = other.state_.outputs_[other.index_];
    return;
  }

  // The encoder ran on a device this session has no EP for, so its buffer cannot be bound here.
  // Stage the features through a copy onto a device this session can read.
  auto info = other.features_->GetTensorTypeAndShapeInfo();
  auto producer_shape = info->GetShape();
  features_ = OrtValue::CreateTensor(consumer_device.GetAllocator(), producer_shape, info->GetElementType());
  if (info->GetElementCount() != 0) {
    ByteWrapTensor(consumer_device, *features_).CopyFrom(ByteWrapTensor(producer_device, *other.features_));
  }
  state_.inputs_[index_] = features_.get();
}

void MultiModalFeatures::AllocateEmptyFeatures() {
  // Skip if already allocated (avoids redundant allocation when called from
  // both EmbeddingState::SetExtraInputs and the pipeline prompt path)
  if (features_ && state_.inputs_[index_] == features_.get()) return;
  features_ = OrtValue::CreateTensor(state_.p_session_device_inputs_->GetAllocator(), shape_, type_);
  state_.inputs_[index_] = features_.get();
}

void MultiModalFeatures::ReshapeFeatures(std::vector<int64_t> new_shape) {
  if (!features_) return;
  auto old_info = features_->GetTensorTypeAndShapeInfo();
  int64_t old_count = static_cast<int64_t>(old_info->GetElementCount());
  int64_t new_count = 1;
  for (auto d : new_shape) new_count *= d;
  if (old_count != new_count || old_count == 0) return;

  auto old_features = std::move(features_);
  // Only encoder outputs are reshaped; they live on the session's own device.
  auto& device = *state_.p_session_device_;
  features_ = OrtValue::CreateTensor(device.GetAllocator(), new_shape, type_);
  auto src = ByteWrapTensor(device, *old_features);
  auto dst = ByteWrapTensor(device, *features_);
  dst.CopyFrom(src);
  shape_ = std::move(new_shape);
  if (mode_ == Mode::Output && index_ != ~0U) {
    state_.outputs_[index_] = features_.get();
  }
}

}  // namespace Generators
