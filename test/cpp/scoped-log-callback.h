// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <ostream>
#include <string_view>

#include "logging.h"

namespace Generators::test {

// Routes logs to `callback` with warnings enabled, then unregisters it and restores the previous
// flags on every exit, including a failed assertion or a thrown exception.
class ScopedLogCallback {
 public:
  explicit ScopedLogCallback(CallbackFn callback) : enabled_{g_log.enabled}, warning_{g_log.warning} {
    SetLogBool("enabled", true);
    SetLogBool("warning", true);
    SetLogCallback(callback);
  }
  ~ScopedLogCallback() {
    SetLogCallback(nullptr);
    SetLogBool("enabled", enabled_);
    SetLogBool("warning", warning_);
  }
  ScopedLogCallback(const ScopedLogCallback&) = delete;
  ScopedLogCallback& operator=(const ScopedLogCallback&) = delete;

 private:
  bool enabled_;
  bool warning_;
};

}  // namespace Generators::test
