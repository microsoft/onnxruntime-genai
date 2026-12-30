#pragma once

#include <deque>
#include <optional>

#include "../../span.h"

namespace Generators {

struct PresetExtraInputs {
  PresetExtraInputs(State& state);
  void Add(std::optional<std::span<const std::string>> allowed_input_names = std::nullopt);

 private:
  using FuncType = std::function<std::unique_ptr<OrtValue>()>;
  State& state_;
  std::unordered_map<std::string, FuncType> registry_;
  std::vector<std::unique_ptr<OrtValue>> extra_inputs_;
  // std::deque preserves element and SSO c_str() addresses stored in state_.input_names_ across push_back.
  std::deque<std::string> extra_input_names_;
};

struct ExtraInputs {
  ExtraInputs(State& state);
  void Add(const std::vector<ExtraInput>& extra_inputs,
           std::optional<std::span<const std::string>> allowed_input_names = std::nullopt);

 private:
  State& state_;
  const Model& model_{state_.model_};
  PresetExtraInputs registrar_{state_};
};

}  // namespace Generators
