// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Entry point of libdspine2_ops.so: registers every DSPINE2_REGISTER_OP of ops/*.cu in the com.dspine2 domain.
#include <mutex>

#include "common.h"

namespace dspine2 {

std::vector<OpFactory>& Registry() {
  static std::vector<OpFactory> registry;
  return registry;
}

}  // namespace dspine2

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base) {
  static std::once_flag once;
  static std::unique_ptr<Ort::CustomOpDomain> domain;
  static std::vector<std::unique_ptr<Ort::Custom::OrtLiteCustomOp>> ops;
  try {
    Ort::InitApi(api_base->GetApi(ORT_API_VERSION));
    std::call_once(once, []() {
      domain = std::make_unique<Ort::CustomOpDomain>(dspine2::kDomain);
      for (const auto& factory : dspine2::Registry()) {
        ops.emplace_back(factory());
        domain->Add(ops.back().get());
      }
    });
    Ort::UnownedSessionOptions session_options(options);
    session_options.Add(*domain);
  } catch (const std::exception& e) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
  }
  return nullptr;
}
