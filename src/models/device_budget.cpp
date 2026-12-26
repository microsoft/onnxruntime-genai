// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "generator/generators.h"
#include "device_budget.h"
#include "model.h"
#include "session_options.h"

#include <algorithm>
#include <random>

namespace Generators {
namespace {
using Session = Config::SessionOptions;

const Config::ProviderOptions& ActiveProvider(const Session& session) {
  if (session.providers.size() != 1)
    throw std::runtime_error("A model budget requires one active device provider per session");
  for (const auto& p : session.provider_options)
    if (p.name == session.providers.front()) return p;
  throw std::runtime_error("Missing active provider options for model budget");
}

std::string NewModelId() {
  std::random_device random;
  std::uniform_int_distribution<unsigned> nibble(0, 15);
  std::string id(32, '0');
  for (auto& c : id)
    c = "0123456789abcdef"[nibble(random)];
  return id;
}

}  // namespace

void ResolveModelBudget(Config& config) {
  config.generator_budget.reset();
  const auto total = config.DeviceMemoryBudgetBytes();
  if (!total) return;
  if (config.engine.dynamic_batching) {
    // Project the resolved value only on the private model copy. Existing
    // Engine consumers still take their measurement before loading weights.
    config.model.device_memory_budget_bytes = total;
    config.engine.dynamic_batching->device_memory_budget_bytes = total;
    return;
  }
  const auto& decoder = config.model.decoder;
  if (config.engine.static_batching || config.model.type != "qwen3_5" || config.model.draft ||
      !decoder.pipeline.empty() || config.model.vision.filename.empty() || config.model.embedding.filename.empty() ||
      (decoder.sliding_window && decoder.sliding_window->slide_inputs))
    throw std::runtime_error("Model budgeting requires a supported Engine or a qwen3_5 text Generator");
  if (!decoder.shared_initializers.empty() || !config.model.embedding.shared_initializers.empty())
    throw std::runtime_error("Model budgeting requires model-local initializers");
  const size_t capacity = config.package_context_limit.value_or(config.search.max_length);
  const size_t chunk = config.search.chunk_size.value_or(0);
  if (!chunk || !capacity || chunk > capacity || chunk > config.package_chunk_limit.value_or(capacity) ||
      config.search.max_length <= 0 || static_cast<size_t>(config.search.max_length) > capacity ||
      config.search.num_beams != 1 || config.search.batch_size != 1 || !config.search.past_present_share_buffer)
    throw std::runtime_error("Invalid model budget context, prefill or batch limits");
  config.generator_budget = Config::GeneratorBudget{*total, capacity, chunk};
}

// GenAI owns these buffers independently of any ORT run. Allocate them
// through Reserve so they cannot draw down the decoder's workspace reservation.
struct DeviceMemoryBudget::OutsideGraphAllocator : OrtAllocator {
  explicit OutsideGraphAllocator(Ort::Allocator& allocator) : OrtAllocator{}, allocator_(allocator) {
    version = ORT_API_VERSION;
    Alloc = [](OrtAllocator* self, size_t bytes) {
      auto& a = static_cast<OutsideGraphAllocator*>(self)->allocator_;
      return a.Reserve(&a, bytes);
    };
    Reserve = Alloc;
    Free = [](OrtAllocator* self, void* ptr) {
      static_cast<OutsideGraphAllocator*>(self)->allocator_.Free(ptr);
    };
    Info = [](const OrtAllocator* self) -> const OrtMemoryInfo* {
      return &static_cast<const OutsideGraphAllocator*>(self)->allocator_.GetInfo();
    };
  }
  Ort::Allocator& allocator_;
};

DeviceInterface* DeviceMemoryBudget::Append(OrtSessionOptions& options, const Session& session, bool owner) {
  const auto& provider = ActiveProvider(session);
  if (provider.name != provider_name_)
    throw std::runtime_error("A budgeted model cannot span multiple devices or providers");
  const auto devices = ApplyDeviceFiltering(provider, provider_.devices);
  if (devices.size() != 1)
    throw std::runtime_error("A model budget requires one selected device");
  if (ep_ && ep_ != devices.front())
    throw std::runtime_error("A budgeted model cannot span multiple devices or providers");
  if (!ep_) {
    const auto* memory = devices.front()->GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
    if (!memory || memory->GetDeviceId() < 0)
      throw std::runtime_error("Cannot identify the selected model budget device");
    device_ = provider_.create_device(memory->GetDeviceId());
    ep_ = devices.front();
  }
  options.AddConfigEntry("genai.model_budget.id", id_.c_str());
  if (owner) {
    options.AddConfigEntry("genai.model_budget.bytes", std::to_string(limits_.bytes).c_str());
    options.AddConfigEntry("genai.model_budget.context", std::to_string(limits_.context_limit).c_str());
    options.AddConfigEntry("genai.model_budget.chunk", std::to_string(limits_.chunk_limit).c_str());
    options.AddConfigEntry("genai.model_budget.batch", "1");
  }
  options.AppendExecutionProvider_V2(GetOrtEnv(), devices, {provider.options.begin(), provider.options.end()});
  return device_.get();
}

DeviceMemoryBudget::DeviceMemoryBudget(const Config& config)
    : provider_(OpenBudgetProvider(ActiveProvider(config.model.decoder.session_options).name)),
      limits_(*config.generator_budget), id_(NewModelId()),
      provider_name_(config.model.decoder.session_options.providers.front()) {}

DeviceMemoryBudget::~DeviceMemoryBudget() = default;

void DeviceMemoryBudget::Bind(std::shared_ptr<OrtSession> session) {
  owner_ = std::move(session);
  session_allocator_ = Ort::Allocator::Create(*owner_, *ep_->GetMemoryInfo(OrtDeviceMemoryType_DEFAULT));
  if (!session_allocator_->Reserve || Stat("Limit") != std::to_string(limits_.bytes))
    throw std::runtime_error("Provider did not bind the requested model allocator");
  allocator_ = std::make_unique<OutsideGraphAllocator>(*session_allocator_);
  device_->InitOrt(*Ort::api, *static_cast<Ort::Allocator*>(static_cast<OrtAllocator*>(allocator_.get())));
}

std::string DeviceMemoryBudget::Stat(const char* key) const {
  OrtKeyValuePairs* raw = nullptr;
  Ort::ThrowOnError(Ort::api->AllocatorGetStats(session_allocator_.get(), &raw));
  std::unique_ptr<OrtKeyValuePairs, decltype(Ort::api->ReleaseKeyValuePairs)> stats(raw, Ort::api->ReleaseKeyValuePairs);
  const auto* value = raw ? Ort::api->GetKeyValue(raw, key) : nullptr;
  return value ? value : "";
}

std::string DeviceMemoryBudget::Describe() const {
  auto description = "Model device memory budget (bytes) limit=" + std::to_string(limits_.bytes);
  if (allocator_)
    description += " used=" + Stat("InUse") + " peak=" + Stat("MaxInUse");
  return description;
}

DeviceMemoryBudget::GeneratorLease::GeneratorLease(const DeviceMemoryBudget& budget)
    : budget_(budget) {
  bool expected = false;
  if (!budget_.generator_live_.compare_exchange_strong(expected, true))
    throw std::runtime_error("The model device memory budget supports one active Generator per Model");
}

DeviceMemoryBudget::GeneratorLease::~GeneratorLease() {
  budget_.generator_live_.store(false);
}

}  // namespace Generators
