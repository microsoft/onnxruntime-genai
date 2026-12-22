// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/florence2.h"
#include "models/preprocessing/florence2_processor.h"
#include "models/preprocessing/genai_tokenizer.h"

namespace Generators {

std::string Florence2Processor::ExpandPrompt(std::string_view prompt) {
  struct Task {
    std::string_view tag, prefix, suffix;
    bool takes_input{};
  };
  constexpr Task tasks[]{
      {"<CAPTION>", "What does the image describe?", {}},
      {"<DETAILED_CAPTION>", "Describe in detail what is shown in the image.", {}},
      {"<MORE_DETAILED_CAPTION>", "Describe with a paragraph what is shown in the image.", {}},
      {"<OCR>", "What is the text in the image?", {}},
      {"<OCR_WITH_REGION>", "What is the text in the image, with regions?", {}},
      {"<OD>", "Locate the objects with category name in the image.", {}},
      {"<DENSE_REGION_CAPTION>", "Locate the objects in the image, with their descriptions.", {}},
      {"<REGION_PROPOSAL>", "Locate the region proposals in the image.", {}},
      {"<CAPTION_TO_PHRASE_GROUNDING>", "Locate the phrases in the caption: ", {}, true},
      {"<REFERRING_EXPRESSION_SEGMENTATION>", "Locate ", " in the image with mask", true},
      {"<REGION_TO_SEGMENTATION>", "What is the polygon mask of region ", {}, true},
      {"<OPEN_VOCABULARY_DETECTION>", "Locate ", " in the image.", true},
      {"<REGION_TO_CATEGORY>", "What is the region ", "?", true},
      {"<REGION_TO_DESCRIPTION>", "What does the region ", " describe?", true},
      {"<REGION_TO_OCR>", "What text is in the region ", "?", true},
  };
  for (const auto& task : tasks) {
    if (prompt.substr(0, task.tag.size()) != task.tag)
      continue;
    const auto suffix = prompt.substr(task.tag.size());
    if (suffix.empty() == task.takes_input)
      throw std::runtime_error("Invalid input for Florence-2 task " + std::string{task.tag});
    return std::string{task.prefix}.append(suffix).append(task.suffix);
  }
  return std::string{prompt};
}

namespace {

void AddIds(NamedTensors& tensors, std::string_view name, std::span<const int32_t> ids, Ort::Allocator& allocator) {
  const std::array<int64_t, 2> shape{1, static_cast<int64_t>(ids.size())};
  auto tensor = OrtValue::CreateTensor<int32_t>(allocator, shape);
  std::copy(ids.begin(), ids.end(), tensor->GetTensorMutableData<int32_t>());
  tensors.emplace(std::string{name}, std::make_shared<Tensor>(std::move(tensor)));
}

}  // namespace

Florence2Processor::Florence2Processor(Config& config, const SessionInfo& session_info)
    : pixel_type_{session_info.GetInputDataType(config.model.vision.inputs.pixel_values)},
      pixel_name_{config.model.vision.inputs.pixel_values},
      decoder_start_{config.model.decoder_start_token_id},
      bos_{config.model.bos_token_id},
      visual_tokens_{config.model.vision.num_visual_tokens},
      source_limit_{config.model.context_length - visual_tokens_} {
  const auto path = (config.config_path / fs::path(config.model.vision.config_filename)).string();
  CheckResult(OrtxCreateProcessor(image_processor_.ToBeAssigned(), path.c_str()));
}

void Florence2Processor::ConfigureTokenizer(Tokenizer& tokenizer) const {
  const char* keys[]{"add_special_tokens", "skip_special_tokens"};
  const char* values[]{"true", "false"};
  tokenizer.UpdateOptions(keys, values, 2);
}

std::unique_ptr<NamedTensors> Florence2Processor::Process(const Tokenizer& tokenizer, const Payload& payload) const {
  if (!payload.images || payload.images->num_images_ != 1 || payload.audios ||
      payload.prompts.size() > 1 || (!payload.prompts.empty() && !payload.prompts[0]))
    throw std::runtime_error("Florence-2 requires one image and one prompt, without audio");
  const auto prompt = ExpandPrompt(payload.prompts.empty() ? payload.prompt : payload.prompts[0]);
  if (prompt.empty())
    throw std::runtime_error("Florence-2 requires a nonempty prompt");
  const auto source = tokenizer.Encode(prompt.c_str());
  if (source.empty() || source.size() > static_cast<size_t>(source_limit_))
    throw std::runtime_error("Florence-2 prompt exceeds the encoder input limit");

  auto tensors = std::make_unique<NamedTensors>();
  auto& allocator = Ort::Allocator::GetWithDefaultOptions();
  const std::array<int32_t, 2> seed{decoder_start_, bos_};
  AddIds(*tensors, Config::Defaults::InputIdsName, seed, allocator);
  AddIds(*tensors, Florence2Model::SourceIds, source, allocator);
  const std::vector<int32_t> mask(source.size(), 1);
  AddIds(*tensors, Florence2Model::SourceMask, mask, allocator);
  const std::array<int64_t, 1> count_shape{1};
  auto image_tokens = OrtValue::CreateTensor<int64_t>(allocator, count_shape);
  *image_tokens->GetTensorMutableData<int64_t>() = visual_tokens_;
  tensors->emplace(Config::Defaults::NumImageTokens, std::make_shared<Tensor>(std::move(image_tokens)));

  ort_extensions::OrtxObjectPtr<OrtxTensorResult> result;
  CheckResult(OrtxImagePreProcess(image_processor_.get(), payload.images->images_.get(), result.ToBeAssigned()));
  ort_extensions::OrtxObjectPtr<OrtxTensor> pixels;
  CheckResult(OrtxTensorResultGetAt(result.get(), 0, pixels.ToBeAssigned()));
  EmplaceProcessedTensor(thread_pool_, *tensors, pixel_name_, pixels.get(), pixel_type_, allocator);
  return tensors;
}

}  // namespace Generators
