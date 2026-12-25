// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "../models/model.h"

namespace Generators {

class PrefixSnapshotCache;

std::optional<size_t> NativeSnapshotDeviceMemoryLimit(
    const Config::Engine::DynamicBatching& settings, std::optional<size_t> initial_free_bytes,
    size_t free_bytes, size_t snapshot_bytes);

class NativeDeviceMemoryBudget {
 public:
  explicit NativeDeviceMemoryBudget(const Model& model) : model_{model} {}
  void Configure(const std::optional<Config::Engine::DynamicBatching>& settings,
                 const std::shared_ptr<PrefixSnapshotCache>& cache);
  // Bounds the snapshots in device memory by what the settings leave. Throws when they do not leave anything.
  void Refresh() const { SetSnapshotLimit(true); }
  // The same before a snapshot is taken. With nothing left the device memory takes no snapshots: they are optional, so a
  // request must not fail for want of one.
  void RefreshForCapture() const { SetSnapshotLimit(false); }
  // Moves `bytes` of snapshots out of the device memory, or drops them when no other tier takes them, if the settings bound
  // them. They may come back with the next Refresh(). Returns false when nothing changed.
  bool EvictSnapshots(size_t bytes) const;


 private:
  void SetSnapshotLimit(bool required) const;

  const Model& model_;
  Config::Engine::DynamicBatching settings_;
  std::weak_ptr<PrefixSnapshotCache> snapshots_;
};

}  // namespace Generators
