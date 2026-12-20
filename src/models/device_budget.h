// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <atomic>
#include <memory>
#include <string>
#include "config.h"

namespace Generators {
struct DeviceInterface;

void ResolveModelBudget(Config& config);

// The provider adapter owns registration and creates a private device view.
// Routing and provider-specific options never enter the model budget.
struct BudgetProvider {
  std::vector<const OrtEpDevice*> devices;
  std::unique_ptr<DeviceInterface> (*create_device)(int);
  std::shared_ptr<void> registration;
};
BudgetProvider OpenBudgetProvider(const std::string& provider);

class DeviceMemoryBudget {
 public:
  explicit DeviceMemoryBudget(const Config& config);
  ~DeviceMemoryBudget();
  DeviceMemoryBudget(const DeviceMemoryBudget&) = delete;
  DeviceMemoryBudget& operator=(const DeviceMemoryBudget&) = delete;

  DeviceInterface* Append(OrtSessionOptions& options, const Config::SessionOptions& session, bool owner);
  void Bind(std::shared_ptr<OrtSession> session);
  std::string Describe() const;

  class GeneratorLease {
   public:
    explicit GeneratorLease(const DeviceMemoryBudget& budget);
    ~GeneratorLease();
    GeneratorLease(const GeneratorLease&) = delete;
    GeneratorLease& operator=(const GeneratorLease&) = delete;

   private:
    const DeviceMemoryBudget& budget_;
  };

 private:
  BudgetProvider provider_;  // Keeps the EP registered through session teardown.
  const Config::GeneratorBudget limits_;
  const std::string id_;
  const std::string provider_name_;
  const OrtEpDevice* ep_{};
  std::shared_ptr<OrtSession> owner_;
  std::unique_ptr<Ort::Allocator> session_allocator_;
  struct OutsideGraphAllocator;
  std::unique_ptr<OutsideGraphAllocator> allocator_;
  std::unique_ptr<DeviceInterface> device_;
  std::string Stat(const char* key) const;
  mutable std::atomic<bool> generator_live_{false};
};

}  // namespace Generators
