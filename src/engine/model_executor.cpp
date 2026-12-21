// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "model_executor.h"
#include "decoders/simple_decoder.h"

#include <string_view>
#include <typeinfo>

namespace Generators {

ExecutionFailureKind ClassifyOrtExecutionFailure(std::string_view message) {
  // ORT has no resource-exhaustion status code, so this is coupled to its BFC arena diagnostic.
  if (message.find("Failed to allocate memory for requested buffer") !=
      std::string_view::npos) {
    return ExecutionFailureKind::CapacityExceeded;
  }
  return ExecutionFailureKind::Unknown;
}

namespace {

std::unique_ptr<Decoder> CreateDecoder(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager) {
  if (auto decoder_only_model = std::dynamic_pointer_cast<DecoderOnly_Model>(model)) {
    return std::make_unique<SimpleDecoder>(decoder_only_model, cache_manager);
  }

  throw std::runtime_error("The model type is not supported for decoding. Expected a decoder-only model.");
}

}  // namespace

std::unique_ptr<ModelExecutor> ModelExecutor::Create(std::shared_ptr<Model> model,
                                                     std::shared_ptr<CacheManager> cache_manager) {
  return std::make_unique<DecoderModelExecutor>(model, cache_manager);
}

DecoderModelExecutor::DecoderModelExecutor(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager)
    : DecoderModelExecutor{model, cache_manager,
                           CreateDecoder(model, cache_manager)} {}

DecoderModelExecutor::DecoderModelExecutor(
    std::shared_ptr<Model> model,
    std::shared_ptr<CacheManager> cache_manager,
    std::unique_ptr<Decoder> decoder)
    : model_{std::move(model)},
      cache_manager_{std::move(cache_manager)},
      decoder_{std::move(decoder)} {
  if (!decoder_) {
    throw std::invalid_argument("DecoderModelExecutor requires a decoder.");
  }
}

void DecoderModelExecutor::Decode(ScheduledRequests& scheduled_requests,
                                  ExecutionContext& context) {
  try {
    cache_manager_->PrepareStep(scheduled_requests.Requests(), context);
    context.block_table_columns = cache_manager_->BlockTableColumns();
    decoder_->Decode(scheduled_requests, context);
  } catch (const Ort::Exception& error) {
    const auto failure_kind = ClassifyOrtExecutionFailure(error.what());
    if (failure_kind == ExecutionFailureKind::CapacityExceeded) {
      throw ModelExecutionError{
          failure_kind,
          std::string{"Model execution exceeded available memory. Cause: "} +
              error.what(),
      };
    }
    throw;
  }
}

bool DecoderModelExecutor::SupportsDraftVerification() const {
  return DecoderLogitsArePerToken(*model_);
}

bool DecoderModelExecutor::SupportsDraftTreeVerification() const {
  if (!SupportsDraftVerification()) {
    return false;
  }
  // The decoder binds one int32 parent index per packed query row.
  const std::string& name = model_->config_->model.decoder.inputs.tree_parent_ids;
  return !name.empty() && model_->session_info_.HasInput(name) &&
         model_->session_info_.GetInputDataType(name) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
         model_->session_info_.GetInputShape(name).size() == 1;
}

}  // namespace Generators
