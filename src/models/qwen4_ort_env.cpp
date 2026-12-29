// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "qwen4_ort_env.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "onnxruntime_api.h"

namespace Generators {

namespace {

std::recursive_mutex& EnvironmentMutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

// A null `value` removes the variable.
void WriteEnvironmentVariable(const std::string& name, const std::string* value) {
#if defined(_WIN32)
  // The CRT removes a variable that is set to the empty string.
  const bool written = _putenv_s(name.c_str(), value ? value->c_str() : "") == 0;
#else
  const bool written = (value ? setenv(name.c_str(), value->c_str(), 1) : unsetenv(name.c_str())) == 0;
#endif
  if (!written) throw std::runtime_error("qwen4_graph: cannot update the environment variable " + name);
}

}  // namespace

Qwen4OrtEnvScope::Qwen4OrtEnvScope(const std::vector<Qwen4OrtEnvVariable>& variables) : lock_{EnvironmentMutex()} {
  try {
    saved_.reserve(variables.size());
    for (const Qwen4OrtEnvVariable& variable : variables) {
      const char* current = std::getenv(variable.name.c_str());
      if (variable.only_if_unset && current != nullptr) continue;
      saved_.push_back(Saved{variable.name, variable.value, current ? std::optional<std::string>{current} : std::nullopt});
      WriteEnvironmentVariable(variable.name, &variable.value);
    }
  } catch (...) {
    Restore();
    throw;
  }
}

Qwen4OrtEnvScope::~Qwen4OrtEnvScope() { Restore(); }

bool Qwen4OrtEnvScope::StillPublished(const char* name) const {
  for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
    if (it->name != name) continue;
    const char* current = std::getenv(name);
    return current != nullptr && it->published == current;
  }
  return false;
}

void Qwen4OrtEnvScope::Restore() noexcept {
  for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
    try {
      WriteEnvironmentVariable(it->name, it->previous ? &*it->previous : nullptr);
    } catch (...) {
      // Nothing sensible is left to do when the environment cannot be written back.
    }
  }
  saved_.clear();
}

bool Qwen4OrtRunHints::CompletesPrompt(size_t end, Qwen4SlotMask participants) const {
  CheckParticipants(participants);
  if (warmup_ || end == 0) return false;
  for (size_t slot = 0; slot < slots_.size(); ++slot) {
    const size_t expected = slots_[slot].expected_prompt_tokens;
    if ((participants & Qwen4SlotBit(slot)) != 0 ? expected != end : expected != 0) return false;
  }
  return true;
}

bool Qwen4OrtRunHints::ApplyRunConfigEntries(OrtRunOptions& options, const Qwen4PromptRunHints* prompt) const {
  auto set_flag = [&](const char* key, bool enabled, bool write_default) {
    const char* value = enabled ? "1" : "0";
    const char* current = Ort::api->GetRunConfigEntry(&options, key);
    if (current ? std::strcmp(current, value) == 0 : !enabled && !write_default) return false;
    options.AddConfigEntry(key, value);
    return true;
  };
  const bool warmup_changed = set_flag(Qwen4OrtRunEntry::kInWarmup, warmup_, true);
  const bool handoff_changed = set_flag(Qwen4OrtRunEntry::kHandoffDone,
                                        !warmup_ && prompt && prompt->handoff_done, false);
  return warmup_changed || handoff_changed;
}

std::vector<Qwen4OrtEnvVariable> Qwen4OrtRunHints::Collect(const Qwen4PromptRunHints* prompt,
                                                           Qwen4SlotMask participants) const {
  CheckParticipants(participants);
  bool new_turn = false;
  for (size_t slot = 0; slot < slots_.size(); ++slot) {
    if ((participants & Qwen4SlotBit(slot)) == 0) continue;
    new_turn = new_turn || slots_[slot].new_turn;
  }
  std::vector<Qwen4OrtEnvVariable> variables;
  if (new_turn) variables.push_back({Qwen4OrtEnv::kNewTurn, "1", false});
  if (prompt != nullptr) {
    if (prompt->total_tokens > 0)
      variables.push_back({Qwen4OrtEnv::kPrefillTotalTokens, std::to_string(prompt->total_tokens), false});
    if (prompt->max_compact_experts > 0) {
      variables.push_back(
          {Qwen4OrtEnv::kCurrentMaxCompactExperts, std::to_string(prompt->max_compact_experts), false});
    }
  }
  if (warmup_) variables.push_back({Qwen4OrtEnv::kInWarmup, "1", false});
  if (deterministic_moe_) variables.push_back({Qwen4OrtEnv::kForceDeterministicMoe, "1", true});
  return variables;
}

void Qwen4OrtRunHints::RunReturned(const Qwen4OrtEnvScope& scope, Qwen4SlotMask participants) {
  CheckParticipants(participants);
  const bool new_turn_consumed = !scope.StillPublished(Qwen4OrtEnv::kNewTurn);
  for (size_t slot = 0; slot < slots_.size(); ++slot) {
    if ((participants & Qwen4SlotBit(slot)) == 0) continue;
    if (slots_[slot].new_turn && new_turn_consumed) slots_[slot].new_turn = false;
  }
}

}  // namespace Generators
