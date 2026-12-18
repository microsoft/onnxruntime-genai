// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/io/adapters.h"
#include "models/model.h"
#include <string>
#include <string_view>

namespace Generators {

Adapter::Adapter(const char* adapter_file_path,
                 const std::shared_ptr<const ExternalInitializerFileSources>& sources) {
  if (sources) {
    const std::string_view raw_path{adapter_file_path ? adapter_file_path : ""};
    const size_t sep = raw_path.find_last_of("/\\");
    const std::string_view basename = (sep == std::string_view::npos) ? raw_path : raw_path.substr(sep + 1);
    mapping_ = sources->Map(std::string{basename});
    OrtLoraAdapter* adapter = nullptr;
    Ort::ThrowOnError(Ort::api->CreateLoraAdapterFromArray(
        mapping_->data, mapping_->size, nullptr, &adapter));
    adapter_.reset(adapter);
  } else {
    adapter_ = OrtLoraAdapter::Create(fs::path(adapter_file_path).c_str());
  }
}

Adapter::~Adapter() = default;

const OrtLoraAdapter* Adapter::AcquireRef() {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_
  // and therefore serializes all access to ref_count_.
  ref_count_++;
  return adapter_.get();
}

void Adapter::ReleaseRef() {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_.
  ref_count_--;
  if (ref_count_ < 0) {
    // Restore invariant so a caller catching the exception doesn't leave the
    // counter in a negative state that would trip later releases too.
    ref_count_++;
    throw std::runtime_error("Adapter ref count went negative.");
  }
}

int32_t Adapter::RefCount() const {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_.
  return ref_count_;
}

Adapters::Adapters(const Model* model)
    : file_sources_(model->config_->external_file_sources_) {}

void Adapters::LoadAdapter(const char* adapter_file_path, const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (adapters_.find(adapter_name) != adapters_.end()) {
    throw std::runtime_error("Adapter already loaded: " + std::string{adapter_name});
  }

  adapters_.emplace(adapter_name, std::make_unique<Adapter>(adapter_file_path, file_sources_));
}

void Adapters::UnloadAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  // Check-and-erase must happen atomically with respect to AcquireAdapter /
  // ReleaseAdapter, which also acquire mutex_. This closes the TOCTOU window
  // where another thread could AcquireRef() between the RefCount() check and
  // the erase(), producing a use-after-free.
  if (adapter->second->RefCount() > 0) {
    throw std::runtime_error("Adapter still in use: " + std::string{adapter_name});
  }

  adapters_.erase(adapter);
}

const OrtLoraAdapter* Adapters::AcquireAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  return adapter->second->AcquireRef();
}

void Adapters::ReleaseAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  adapter->second->ReleaseRef();
}

}  // namespace Generators
