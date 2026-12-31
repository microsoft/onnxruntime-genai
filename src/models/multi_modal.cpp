// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "gemma4_vision_state.h"
#include "lfm3_audio_speech_state.h"
#include "lfm3_vl_vision_state.h"
#include "multi_modal.h"
#include "nemotron_parse.h"
#include "models/io/default_position_inputs.h"
#include "models/io/qwen_vl_position_inputs.h"
#include "models/preprocessing/qwen3_asr_processor.h"
#include "pixtral_vision_state.h"
#include "qwen_vl_state.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "utils.h"
#include <algorithm>
#include <future>
#include <iterator>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>

namespace Generators {

namespace {

// Holds the vector and an index, not an element reference: the first State::Run can grow outputs_ for extra outputs.
struct OrtValuePointerRestore {
  std::vector<OrtValue*>& slots;
  size_t index;
  OrtValue* value;

  ~OrtValuePointerRestore() { slots[index] = value; }
};

int64_t GetNumImageTokens(const std::vector<ExtraInput>& extra_inputs) {
  for (size_t i = 0; i < extra_inputs.size(); ++i) {
    if (extra_inputs[i].name == Config::Defaults::NumImageTokens) {
      assert(extra_inputs[i].tensor->ort_tensor_);
      const int64_t* num_image_tokens_data = extra_inputs[i].tensor->ort_tensor_->GetTensorData<int64_t>();
      return std::accumulate(num_image_tokens_data,
                             num_image_tokens_data + extra_inputs[i].tensor->ort_tensor_->GetTensorTypeAndShapeInfo()->GetElementCount(),
                             0LL);
    }
  }

  return 0;
}

int64_t GetNumAudioTokens(const std::vector<ExtraInput>& extra_inputs,
                          const std::string& audio_sizes_name) {
  for (size_t i = 0; i < extra_inputs.size(); ++i) {
    if (extra_inputs[i].name == audio_sizes_name) {
      assert(extra_inputs[i].tensor->ort_tensor_);
      auto type_and_shape_info = extra_inputs[i].tensor->ort_tensor_->GetTensorTypeAndShapeInfo();
      const auto element_count = type_and_shape_info->GetElementCount();
      if (type_and_shape_info->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        const int64_t* audio_sizes_data = extra_inputs[i].tensor->ort_tensor_->GetTensorData<int64_t>();
        return std::accumulate(audio_sizes_data, audio_sizes_data + element_count, 0LL);
      } else {
        throw std::runtime_error("Unsupported data type " + std::to_string(static_cast<int64_t>(type_and_shape_info->GetElementType())) + " for audio_sizes tensor. Only int64 is supported.");
      }
    }
  }

  return 0;
}

// The processors map the default pixel_values name to model.vision.inputs.pixel_values, so the pixels
// arrive under the configured name when the vision model's input is renamed.
int64_t GetImageFeatureBatchSize(const std::vector<ExtraInput>& extra_inputs, const std::string& pixel_values_name) {
  for (const auto& input : extra_inputs) {
    if (input.name == Config::Defaults::PixelValuesName || input.name == pixel_values_name) {
      assert(input.tensor->ort_tensor_);
      const auto shape = input.tensor->ort_tensor_->GetTensorTypeAndShapeInfo()->GetShape();
      if (shape.size() >= 3) {
        return shape.front();
      }
      break;
    }
  }

  return GetQwenImageCount(extra_inputs);
}

struct TensorDeclaration {
  std::vector<int64_t> shape;
  ONNXTensorElementDataType type{};
};

// What `session` itself declares for `name`. Model::session_info_ merges every component graph
// under one name, so it cannot say which of them has an input or what rank that graph gives it.
std::optional<TensorDeclaration> FindDeclaredInput(const OrtSession& session, const std::string& name) {
  const auto names = session.GetInputNames();
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) {
      const auto type_info = session.GetInputTypeInfo(i);
      const auto& tensor_info = type_info->GetTensorTypeAndShapeInfo();
      return TensorDeclaration{tensor_info.GetShape(), tensor_info.GetElementType()};
    }
  }
  return std::nullopt;
}

std::optional<TensorDeclaration> FindDeclaredOutput(const OrtSession& session, const std::string& name) {
  const auto names = session.GetOutputNames();
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) {
      const auto type_info = session.GetOutputTypeInfo(i);
      const auto& tensor_info = type_info->GetTensorTypeAndShapeInfo();
      return TensorDeclaration{tensor_info.GetShape(), tensor_info.GetElementType()};
    }
  }
  return std::nullopt;
}

const ExtraInput* FindExtraInput(const std::vector<ExtraInput>& extra_inputs, std::string_view name) {
  for (const auto& input : extra_inputs) {
    if (input.name == name) return &input;
  }
  return nullptr;
}

// Sum of a caller-made count tensor. The sum sizes a feature buffer, so it is checked first.
int64_t ReadNemotronOmniTokenCounts(const ExtraInput& input, int64_t context_length) {
  if (!input.tensor || !input.tensor->ort_tensor_) {
    throw std::runtime_error("nemotron_h_omni: " + input.name + " holds no tensor.");
  }
  const OrtValue& value = *input.tensor->ort_tensor_;
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    throw std::runtime_error("nemotron_h_omni: " + input.name + " must be an int64 tensor, got " +
                             TypeToString(info->GetElementType()) + ".");
  }
  // The counts are read on the host, which cannot dereference a device address.
  if (value.GetTensorMemoryInfo().GetDeviceType() != OrtMemoryInfoDeviceType_CPU) {
    throw std::runtime_error("nemotron_h_omni: " + input.name + " must be in CPU memory.");
  }
  const int64_t* counts = value.GetTensorData<int64_t>();
  int64_t total = 0;
  for (size_t i = 0; i < info->GetElementCount(); ++i) {
    if (counts[i] < 0) {
      throw std::runtime_error("nemotron_h_omni: " + input.name + " holds " + std::to_string(counts[i]) +
                               "; a token count cannot be negative.");
    }
    // Every counted token is a position of the prompt, so the context length bounds the sum.
    if (counts[i] > context_length - total) {
      throw std::runtime_error("nemotron_h_omni: " + input.name + " counts more tokens than model.context_length (" +
                               std::to_string(context_length) + ") holds.");
    }
    total += counts[i];
  }
  return total;
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i ? ", " : "") + (shape[i] < 0 ? std::string("?") : std::to_string(shape[i]));
  }
  return text + "]";
}

// Every input an encoder takes has to come with the request, in the element type and the shape
// its graph declares. The encoder's run would refuse the same request, but by then the prompt is
// in the generator's sequence and the generator cannot take a corrected request.
// `sliced_input` names the input whose leading dimension the caller splits over the runs itself.
void CheckNemotronOmniEncoderInputs(const OrtSession& session, const std::string& encoder,
                                    const std::vector<ExtraInput>& extra_inputs, std::string_view sliced_input = {}) {
  const auto names = session.GetInputNames();
  for (size_t i = 0; i < names.size(); ++i) {
    const std::string& name = names[i];
    const ExtraInput* input = FindExtraInput(extra_inputs, name);
    if (!input) {
      throw std::runtime_error(encoder + " takes an input \"" + name + "\" that the request does not supply.");
    }
    if (!input->tensor || !input->tensor->ort_tensor_) {
      throw std::runtime_error(encoder + " takes an input \"" + name + "\", which holds no tensor in this request.");
    }
    // Both would be bound, under one name.
    const auto times = std::count_if(extra_inputs.begin(), extra_inputs.end(),
                                     [&](const ExtraInput& extra) { return extra.name == name; });
    if (times > 1) {
      throw std::runtime_error(encoder + " takes one \"" + name + "\", and this generator was given " +
                               std::to_string(times) + ".");
    }
    const auto declared_info = session.GetInputTypeInfo(i);
    const auto& declared = declared_info->GetTensorTypeAndShapeInfo();
    const auto supplied = input->tensor->ort_tensor_->GetTensorTypeAndShapeInfo();
    if (supplied->GetElementType() != declared.GetElementType()) {
      throw std::runtime_error(encoder + " takes " + name + " as " + TypeToString(declared.GetElementType()) + ", got " +
                               TypeToString(supplied->GetElementType()) + ".");
    }
    const auto declared_shape = declared.GetShape();
    const auto shape = supplied->GetShape();
    bool fits = shape.size() == declared_shape.size();
    for (size_t d = 0; fits && d < shape.size(); ++d) {
      const bool sliced = d == 0 && name == sliced_input && declared_shape[d] == 1;
      fits = declared_shape[d] < 0 || declared_shape[d] == shape[d] || sliced;
    }
    if (!fits) {
      throw std::runtime_error(encoder + " declares " + name + " as " + ShapeToString(declared_shape) + ", got " +
                               ShapeToString(shape) + ".");
    }
  }
}

// How NemotronOmniVisionState runs the encoder on a request's pixels.
struct NemotronOmniVisionPlan {
  int64_t num_runs{1};        // 1, or one run per slice for an encoder traced for batch 1
  int64_t slices_per_run{1};  // slices of pixels each run takes
  size_t output_rank{};       // rank the encoder declares for its rows; 0 without image tokens
};

// Decides the plan from the request's pixels and what the encoder declares, and throws for a
// request the encoder cannot run. Nothing is bound here, so a rejected request leaves no trace.
NemotronOmniVisionPlan PlanNemotronOmniVision(const MultiModalLanguageModel& model, const std::vector<ExtraInput>& extra_inputs,
                                              int64_t num_image_tokens) {
  const auto& vision_config = model.config_->model.vision;
  const std::string& features_name = vision_config.outputs.image_features;
  // The input of the encoder that takes the request's pixels: images, or the frames of a video
  // when a config overlay has swapped the video encoder in for model.vision.
  const std::string& pixel_name = vision_config.inputs.pixel_values;
  const OrtSession& session = *model.vision_session_;

  // A config overlay can also point model.vision at a graph whose input is not pixels, such as a
  // row selection over features computed before this request; with nothing to slice, it runs once.
  NemotronOmniVisionPlan plan;
  int64_t num_slices = 1;
  if (const ExtraInput* pixels = FindExtraInput(extra_inputs, pixel_name); pixels && pixels->tensor && pixels->tensor->ort_tensor_) {
    const auto pixel_shape = pixels->tensor->ort_tensor_->GetTensorTypeAndShapeInfo()->GetShape();
    if (pixel_shape.size() == 4) {
      num_slices = pixel_shape[0];
      const int64_t channels = pixel_shape[1];
      if (num_slices <= 0 || pixel_shape[2] <= 0 || pixel_shape[3] <= 0) {
        throw std::runtime_error("NemotronOmniVisionState: " + pixel_name + " has shape [" + std::to_string(num_slices) + ", " +
                                 std::to_string(channels) + ", " + std::to_string(pixel_shape[2]) + ", " +
                                 std::to_string(pixel_shape[3]) + "]; the slice count, height and width must be positive.");
      }
      if (const auto declared = FindDeclaredInput(session, pixel_name); declared && declared->shape.size() == 4) {
        if (declared->shape[1] > 0 && declared->shape[1] != channels) {
          throw std::runtime_error("NemotronOmniVisionState: " + pixel_name + " has " + std::to_string(channels) +
                                   " channels, but the vision encoder takes " + std::to_string(declared->shape[1]) + ".");
        }
        // An encoder traced for batch 1 runs once per slice. One with a symbolic batch dimension
        // takes every slice in one run (a video encoder that pairs consecutive frames itself).
        if (num_slices > 1 && declared->shape[0] == 1) {
          plan.num_runs = num_slices;
        }
      }
    }
  }
  if (num_image_tokens == 0) {
    return plan;  // A request without image tokens does not run the encoder.
  }

  CheckNemotronOmniEncoderInputs(session, "NemotronOmniVisionState: the vision encoder", extra_inputs, pixel_name);

  const auto declared_features = FindDeclaredOutput(session, features_name);
  if (!declared_features) {
    throw std::runtime_error("NemotronOmniVisionState: the vision encoder has no output \"" + features_name + "\".");
  }
  if (num_image_tokens % plan.num_runs != 0) {
    throw std::runtime_error("NemotronOmniVisionState: " + std::to_string(num_image_tokens) + " image tokens cannot be split over " +
                             std::to_string(plan.num_runs) + " equally sized slices.");
  }
  plan.output_rank = declared_features->shape.size();
  if (plan.output_rank == 3) {
    // [slices, rows of one slice, hidden]: the encoder returns its rows slice by slice, one slice
    // of rows for each slice of pixels. An encoder that merges slices, as one that pairs the
    // frames of a video into tubelets does, has to return [rows, hidden].
    plan.slices_per_run = plan.num_runs > 1 ? 1 : num_slices;
    const int64_t rows_per_run = num_image_tokens / plan.num_runs;
    if (rows_per_run % plan.slices_per_run != 0) {
      throw std::runtime_error("NemotronOmniVisionState: " + std::to_string(rows_per_run) + " image tokens cannot be split over " +
                               std::to_string(plan.slices_per_run) + " equally sized slices.");
    }
  } else if (plan.output_rank != 2) {
    throw std::runtime_error("NemotronOmniVisionState: the vision encoder declares " + features_name + " with rank " +
                             std::to_string(plan.output_rank) + "; [rows, hidden] and [slices, rows, hidden] are supported.");
  }
  return plan;
}

struct NemotronOmniTokenCounts {
  int64_t image{};
  int64_t audio{};
};

// nemotron_h_omni takes audio and video as caller-made named tensors, which no processor has
// checked. A tensor the model has no encoder for, or one whose count says zero, would otherwise
// be dropped without a word and the request answered as if it were text. Everything that can
// refuse a request is checked here, before any of its tensors is bound.
NemotronOmniTokenCounts ValidateNemotronOmniInputs(const MultiModalLanguageModel& model, const GeneratorParams& params,
                                                   const std::vector<ExtraInput>& extra_inputs) {
  const auto& config = model.config_->model;
  struct Media {
    const char* kind;
    const std::string& tensor_name;
    std::string_view counts_name;
    const char* encoder_filename;
    bool has_encoder;
  };
  // Images and the frames of a video both go to the encoder of model.vision, under the name
  // model.vision.inputs.pixel_values gives its input, and both are counted by num_image_tokens.
  const Media media[] = {
      {"image or video", config.vision.inputs.pixel_values, Config::Defaults::NumImageTokens, "model.vision.filename",
       model.vision_session_ != nullptr},
      {"audio", config.speech.inputs.audio_embeds, config.speech.inputs.audio_sizes, "model.speech.filename",
       model.speech_session_ != nullptr},
  };
  int64_t num_media_tokens[2]{};
  for (size_t i = 0; i < std::size(media); ++i) {
    const auto& entry = media[i];
    const ExtraInput* tensor = FindExtraInput(extra_inputs, entry.tensor_name);
    const ExtraInput* counts = FindExtraInput(extra_inputs, entry.counts_name);
    const int64_t num_tokens = counts ? ReadNemotronOmniTokenCounts(*counts, config.context_length) : 0;
    num_media_tokens[i] = num_tokens;
    if ((tensor || num_tokens > 0) && !entry.has_encoder) {
      throw std::runtime_error(std::string("nemotron_h_omni: the request carries ") + entry.kind + " input (" +
                               (tensor ? entry.tensor_name : std::string(entry.counts_name)) +
                               "), but this model has no encoder for it: " + entry.encoder_filename + " is not set.");
    }
    if (tensor && num_tokens == 0) {
      throw std::runtime_error("nemotron_h_omni: " + entry.tensor_name + " was supplied without a positive " +
                               std::string(entry.counts_name) + ", so the encoder would not run. Pass " +
                               std::string(entry.counts_name) + " with the number of rows the encoder returns.");
    }
    if (!tensor && num_tokens > 0) {
      throw std::runtime_error("nemotron_h_omni: " + std::string(entry.counts_name) + " counts " +
                               std::to_string(num_tokens) + " tokens, but no " + entry.tensor_name + " was supplied.");
    }
  }
  const NemotronOmniTokenCounts counts{num_media_tokens[0], num_media_tokens[1]};

  // The feature rows are made once, for one sequence, while beam search repeats the prompt and
  // its placeholders for every beam.
  if ((counts.image > 0 || counts.audio > 0) && params.search.num_beams > 1) {
    throw std::runtime_error(
        "nemotron_h_omni: a request with image, video or audio input does not support beam search; "
        "got num_beams " +
        std::to_string(params.search.num_beams) + ". Set num_beams to 1.");
  }
  if (counts.image > 0) {
    PlanNemotronOmniVision(model, extra_inputs, counts.image);
  }
  if (counts.audio > 0) {
    CheckNemotronOmniEncoderInputs(*model.speech_session_, "nemotron_h_omni: the speech encoder", extra_inputs);
  }
  return counts;
}

// The embedding model writes one feature row at each placeholder token, in order. A prompt with
// fewer placeholders than rows, or more, would still be answered, from the wrong embeddings.
void CheckNemotronOmniPlaceholders(const MultiModalLanguageModel& model, std::span<const int32_t> input_ids,
                                   const NemotronOmniTokenCounts& counts) {
  struct Placeholder {
    const char* kind;
    std::optional<int32_t> token_id;
    int64_t num_rows;
    std::string_view counts_name;
  };
  const Placeholder placeholders[] = {
      {"image", model.image_placeholder_id_, counts.image, Config::Defaults::NumImageTokens},
      {"audio", model.audio_placeholder_id_, counts.audio, model.config_->model.speech.inputs.audio_sizes},
  };
  for (const auto& placeholder : placeholders) {
    if (!placeholder.token_id) continue;  // neither the config nor the tokenizer names the token
    const int64_t in_prompt = std::count(input_ids.begin(), input_ids.end(), *placeholder.token_id);
    if (in_prompt != placeholder.num_rows) {
      throw std::runtime_error(std::string("nemotron_h_omni: the prompt holds ") + std::to_string(in_prompt) + " " +
                               placeholder.kind + " placeholder tokens (id " + std::to_string(*placeholder.token_id) +
                               "), but " + std::string(placeholder.counts_name) + " counts " +
                               std::to_string(placeholder.num_rows) + ". The prompt needs one placeholder for each " +
                               "feature row.");
    }
  }
}

// The id `tokenizer` gives `token`, if the token is in its vocabulary.
std::optional<int32_t> FindTokenId(const Tokenizer& tokenizer, const char* token) {
  try {
    const int32_t id = tokenizer.TokenToTokenId(token);
    const auto encoded = tokenizer.Encode(token);
    if (std::find(encoded.begin(), encoded.end(), id) != encoded.end()) return id;
  } catch (const std::exception&) {
    // Not a token of this tokenizer.
  }
  return std::nullopt;
}

}  // namespace

void DisableCudaGraphCapture(Config::SessionOptions& session_options) {
  for (auto& provider : session_options.provider_options) {
    if (provider.name != "cuda") continue;
    for (auto& option : provider.options) {
      if (option.first == "enable_cuda_graph") option.second = "0";
    }
  }
  for (auto& entry : session_options.config_entries) {
    if (entry.first == "ep.cuda.enable_cuda_graph") entry.second = "0";
  }
}

std::shared_ptr<Model> MultiModalLanguageModel::Create(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech) {
  if (config->model.type == "nemotron_parse")
    return std::make_shared<NemotronParseModel>(std::move(config), ort_env);
  return std::make_shared<MultiModalLanguageModel>(std::move(config), ort_env, vision, speech);
}

MultiModalLanguageModel::MultiModalLanguageModel(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech)
    : Model(std::move(config)) {
  // The CUDA provider takes enable_cuda_graph from the config as it is, whatever disable_graph_capture
  // says. The encoders of nemotron_h_omni are bound to other buffers on every request, so their
  // sessions are created from options with that switch off.
  const bool is_nemotron_omni = config_->model.type == "nemotron_h_omni";
  const auto encoder_session_options = [&](const std::optional<Config::SessionOptions>& own) {
    Config::SessionOptions options = own.has_value() ? own.value() : config_->model.decoder.session_options;
    if (is_nemotron_omni) DisableCudaGraphCapture(options);
    return options;
  };

  // The non-decoder models don't support graph capture because of control flow nodes, so disable graph capture for them
  if (vision) {
    vision_session_options_ = OrtSessionOptions::Create();
    vision_device_ = CreateSessionOptionsFromConfig(encoder_session_options(config_->model.vision.session_options), *vision_session_options_, true, /*disable_graph_capture=*/true);
    vision_session_ = CreateSession(ort_env, config_->model.vision.filename, vision_session_options_.get());
  }

  if (speech) {
    speech_session_options_ = OrtSessionOptions::Create();
    speech_device_ = CreateSessionOptionsFromConfig(encoder_session_options(config_->model.speech.session_options), *speech_session_options_, true, /*disable_graph_capture=*/true);
    speech_session_ = CreateSession(ort_env, config_->model.speech.filename, speech_session_options_.get());
  }

  embedding_session_options_ = OrtSessionOptions::Create();
  embedding_device_ = CreateSessionOptionsFromConfig(config_->model.embedding.session_options.has_value() ? config_->model.embedding.session_options.value() : config_->model.decoder.session_options, *embedding_session_options_, true, /*disable_graph_capture=*/true);
  // E.g. an embedding table tied to the decoder's LM head: one device copy for both sessions.
  AddSharedInitializers(config_->model.embedding.shared_initializers, *embedding_session_options_,
                        embedding_device_ ? *embedding_device_ : *p_device_);

  embedding_session_ = CreateSession(ort_env, config_->model.embedding.filename, embedding_session_options_.get());
  if (!config_->model.engram.filename.empty()) {
    engram_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(
        config_->model.engram.session_options.has_value()
            ? config_->model.engram.session_options.value()
            : config_->model.decoder.session_options,
        *engram_session_options_, true, /*disable_graph_capture=*/true);
    engram_session_ = CreateSession(
        ort_env, config_->model.engram.filename, engram_session_options_.get());
  }
  decoder_session_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());

  const auto& audio_output = config_->model.audio_output;
  if (!audio_output.depthformer.filename.empty() || !audio_output.embedding.filename.empty()) {
    if (audio_output.depthformer.filename.empty() || audio_output.embedding.filename.empty()) {
      throw std::runtime_error("model.audio_output needs both depthformer.filename and embedding.filename.");
    }
    // With speech output these tokens hand the turn to the depthformer; as stop tokens they would end
    // it there instead, which is what a text-only export needs and this one must not have.
    for (const int token : {audio_output.audio_start_token_id, audio_output.text_end_token_id}) {
      if (std::find(config_->model.eos_token_id.begin(), config_->model.eos_token_id.end(), token) !=
          config_->model.eos_token_id.end()) {
        throw std::runtime_error("model.eos_token_id holds " + std::to_string(token) +
                                 ", which model.audio_output uses to start speech. Remove it from eos_token_id.");
      }
    }
    depthformer_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(audio_output.depthformer.session_options.has_value() ? audio_output.depthformer.session_options.value() : config_->model.decoder.session_options, *depthformer_session_options_, true, /*disable_graph_capture=*/true);
    depthformer_session_ = CreateSession(ort_env, audio_output.depthformer.filename, depthformer_session_options_.get());
    audio_embedding_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(audio_output.embedding.session_options.has_value() ? audio_output.embedding.session_options.value() : config_->model.decoder.session_options, *audio_embedding_session_options_, true, /*disable_graph_capture=*/true);
    audio_embedding_session_ = CreateSession(ort_env, audio_output.embedding.filename, audio_embedding_session_options_.get());
  }

  session_info_.Add(*decoder_session_);
  session_info_.Add(*embedding_session_);
  if (engram_session_) {
    session_info_.Add(*engram_session_);
  }
  if (speech) {
    session_info_.Add(*speech_session_);
  }
  if (vision) {
    session_info_.Add(*vision_session_);
  }

  if (is_nemotron_omni) {
    // The tokens the embedding model replaces with feature rows, to check a prompt against its
    // counts: model.image_token_id and model.audio_token_id when the config sets them, else the
    // tokens of the export in the tokenizer. Read here, while the package is known to be in reach.
    const auto configured = [](int token_id) { return token_id > 0 ? std::optional<int32_t>{token_id} : std::nullopt; };
    image_placeholder_id_ = configured(config_->model.image_token_id);
    audio_placeholder_id_ = configured(config_->model.audio_token_id);
    if (!image_placeholder_id_ || !audio_placeholder_id_) {
      std::shared_ptr<Tokenizer> tokenizer;
      try {
        tokenizer = CreateTokenizer();
      } catch (const std::exception&) {
        // A package without tokenizer files is used with token ids the caller makes elsewhere.
      }
      if (tokenizer && !image_placeholder_id_) image_placeholder_id_ = FindTokenId(*tokenizer, "<image>");
      if (tokenizer && !audio_placeholder_id_) audio_placeholder_id_ = FindTokenId(*tokenizer, "<so_embedding>");
    }
  }
}

std::unique_ptr<State> MultiModalLanguageModel::CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const {
  return std::make_unique<MultiModalPipelineState>(*this, sequence_lengths, params);
}

VisionState::VisionState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.vision_device_},
      model_{model} {}

void VisionState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_images, const int64_t num_image_tokens) {
  num_image_tokens_ = num_image_tokens;
  num_images_ = num_images;

  image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Output,  // Optional model input
                                                         model_.config_->model.vision.outputs.image_features,
                                                         num_images_, num_image_tokens_);
  image_features_->Add();
  extra_inputs_.Add(extra_inputs, model_.vision_session_->GetInputNames());
}

DeviceSpan<float> VisionState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.vision.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.vision.run_options.value());
  }

  State::Run(*model_.vision_session_);
  return {};
}

void NemotronOmniVisionState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_images, const int64_t num_image_tokens) {
  // Throws for a request the encoder cannot run, before this state is changed.
  const NemotronOmniVisionPlan plan = PlanNemotronOmniVision(model_, extra_inputs, num_image_tokens);
  num_image_tokens_ = num_image_tokens;
  num_images_ = num_images;
  num_runs_ = plan.num_runs;

  // The embedding model reads the rows of every slice as one [rows, hidden] list. That is the
  // buffer allocated here, whatever rank the encoder declares for its own output.
  image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Output,
                                                         model_.config_->model.vision.outputs.image_features,
                                                         /*batch_size=*/-1, num_image_tokens_);
  image_features_->Add();
  extra_inputs_.Add(extra_inputs, model_.vision_session_->GetInputNames());

  run_output_shape_.clear();
  if (num_image_tokens_ == 0) {
    return;  // A request without image tokens does not run the encoder.
  }
  const int64_t rows_per_run = num_image_tokens_ / num_runs_;
  const int64_t hidden_size = image_features_->GetShape().back();
  if (plan.output_rank == 2) {
    run_output_shape_ = {rows_per_run, hidden_size};
  } else {
    run_output_shape_ = {plan.slices_per_run, rows_per_run / plan.slices_per_run, hidden_size};
  }
}

DeviceSpan<float> NemotronOmniVisionState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.vision.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.vision.run_options.value());
  }
  // The encoder is bound to buffers whose addresses change from run to run, which a captured
  // graph would replay as they were. State::Run opts a run out of capture only when the decoder
  // captures, while a provider follows the capture option of the encoder's own session.
  run_options_->AddConfigEntry("gpu_graph_id", "-1");

  if (run_output_shape_.empty()) {
    throw std::runtime_error("NemotronOmniVisionState: the encoder can only run on a request that carries image tokens.");
  }

  const auto& vision_config = model_.config_->model.vision;
  auto find = [](const std::vector<const char*>& names, const std::string& wanted, const char* kind) {
    for (size_t i = 0; i < names.size(); ++i) {
      if (wanted == names[i]) return i;
    }
    throw std::runtime_error(std::string("NemotronOmniVisionState: vision ") + kind + " \"" + wanted + "\" is not bound.");
  };
  const size_t features_index = find(output_names_, vision_config.outputs.image_features, "output");
  OrtValue* feature_batch = outputs_[features_index];
  const auto features_info = feature_batch->GetTensorTypeAndShapeInfo();
  const auto features_type = features_info->GetElementType();
  const size_t features_byte_count = features_info->GetElementCount() * Ort::SizeOf(features_type);

  if (num_runs_ == 1) {
    if (features_info->GetShape() == run_output_shape_) {
      State::Run(*model_.vision_session_);
      return {};
    }
    // The same bytes under the rank this encoder declares.
    auto reshaped_features = feature_batch->CreateTensorView(0, features_byte_count, run_output_shape_, features_type);
    const OrtValuePointerRestore restore_features{outputs_, features_index, feature_batch};
    outputs_[features_index] = reshaped_features.get();
    State::Run(*model_.vision_session_);
    return {};
  }

  const size_t pixel_index = find(input_names_, vision_config.inputs.pixel_values, "input");
  OrtValue* pixel_batch = inputs_[pixel_index];
  const auto pixel_info = pixel_batch->GetTensorTypeAndShapeInfo();
  const auto pixel_shape = pixel_info->GetShape();  // [num_slices, channels, height, width]
  const auto pixel_type = pixel_info->GetElementType();
  const size_t pixel_slice_bytes = static_cast<size_t>(pixel_shape[1] * pixel_shape[2] * pixel_shape[3]) * Ort::SizeOf(pixel_type);
  const size_t feature_slice_bytes = features_byte_count / static_cast<size_t>(num_runs_);
  const std::vector<int64_t> slice_shape{1, pixel_shape[1], pixel_shape[2], pixel_shape[3]};

  // Where a tensor can be bound at a byte offset from a buffer's address (host memory, and the
  // devices that say so), each run reads its slice of pixel_values and writes its rows of
  // image_features in place, and nothing is copied. Elsewhere that address is a buffer handle and
  // an offset from it names no memory, so each run gets tensors of its own. A copy at an offset
  // stages its whole buffer through the host on those devices, so the batches cross once each:
  // pixel_values down before the first run, image_features up after the last.
  DeviceInterface& pixel_device = DeviceForTensor(*pixel_batch, *p_session_device_);
  const bool view_pixels = CanBindOffsetViews(pixel_device);
  DeviceSpan<uint8_t> pixel_bytes;
  std::span<const uint8_t> host_pixels;
  if (!view_pixels) {
    pixel_bytes = ByteWrapTensor(pixel_device, *pixel_batch);
    host_pixels = pixel_bytes.CopyDeviceToCpu();
  }
  DeviceInterface& features_device = DeviceForTensor(*feature_batch, *p_session_device_);
  const bool view_features = CanBindOffsetViews(features_device);
  DeviceSpan<uint8_t> features_bytes;
  std::span<uint8_t> host_features;
  if (!view_features) {
    features_bytes = ByteWrapTensor(features_device, *feature_batch);
    host_features = features_bytes.CpuSpan();
  }

  // Each run binds one slice's tensors, which die with their loop iteration.
  const OrtValuePointerRestore restore_pixels{inputs_, pixel_index, pixel_batch};
  const OrtValuePointerRestore restore_features{outputs_, features_index, feature_batch};

  for (int64_t slice = 0; slice < num_runs_; ++slice) {
    const size_t pixel_offset = static_cast<size_t>(slice) * pixel_slice_bytes;
    const size_t feature_offset = static_cast<size_t>(slice) * feature_slice_bytes;
    std::unique_ptr<OrtValue> slice_pixels;
    if (view_pixels) {
      slice_pixels = pixel_batch->CreateTensorView(pixel_offset, pixel_slice_bytes, slice_shape, pixel_type);
    } else {
      slice_pixels = OrtValue::CreateTensor(pixel_device.GetAllocator(), slice_shape, pixel_type);
      ByteWrapTensor(pixel_device, *slice_pixels).CopyFromCpu(host_pixels.subspan(pixel_offset, pixel_slice_bytes));
    }
    std::unique_ptr<OrtValue> slice_features;
    if (view_features) {
      slice_features = feature_batch->CreateTensorView(feature_offset, feature_slice_bytes, run_output_shape_, features_type);
    } else {
      slice_features = OrtValue::CreateTensor(features_device.GetAllocator(), run_output_shape_, features_type);
    }

    inputs_[pixel_index] = slice_pixels.get();
    outputs_[features_index] = slice_features.get();
    State::Run(*model_.vision_session_);
    if (!view_features) {
      auto slice_bytes = ByteWrapTensor(features_device, *slice_features);
      const auto host_slice = slice_bytes.CopyDeviceToCpu();
      std::copy(host_slice.begin(), host_slice.end(), host_features.subspan(feature_offset, feature_slice_bytes).begin());
    }
  }
  if (!view_features) {
    features_bytes.CopyCpuToDevice();
  }
  return {};
}

std::unique_ptr<VisionState> CreateVisionState(const MultiModalLanguageModel& model, const GeneratorParams& params) {
  if (model.config_->model.type == "nemotron_h_omni") {
    return std::make_unique<NemotronOmniVisionState>(model, params);
  }
  if (ModelType::IsQwenVLFamily(model.config_->model.type)) {
    return std::make_unique<QwenVisionState>(model, params);
  }
  if (model.config_->model.type == "gemma4") {
    return std::make_unique<Gemma4VisionState>(model, params);
  }
  if (ModelType::IsPixtralFamily(model.config_->model.type)) {
    return std::make_unique<PixtralVisionState>(model, params);
  }
  if (model.config_->model.type == "lfm3_vl") {
    return std::make_unique<Lfm3VlVisionState>(model, params);
  }
  return std::make_unique<VisionState>(model, params);
}

SpeechState::SpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.speech_device_},
      model_{model} {}

void SpeechState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens) {
  num_audio_tokens_ = num_audio_tokens;

  // Allocate 3D [batch, num_audio_tokens, hidden_size] matching the speech ONNX model's
  // output rank. Will be reshaped to 2D before passing to the embedding model.
  audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Output,
                                                         model_.config_->model.speech.outputs.audio_features,
                                                         params_->BatchBeamSize(), num_audio_tokens_);
  audio_features_->Add();
  extra_inputs_.Add(extra_inputs, model_.speech_session_->GetInputNames());
}

DeviceSpan<float> SpeechState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.speech.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.speech.run_options.value());
  }
  State::Run(*model_.speech_session_);
  return {};
}

void Lfm2AudioSpeechState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens) {
  // The feature buffer is one sequence wide, so beams would fail as a shape mismatch inside the
  // encoder. The reference decodes greedily.
  if (params_->search.num_beams > 1) {
    throw std::runtime_error("Lfm2AudioSpeechState: beam search is not supported for " + model_.config_->model.type +
                             "; got num_beams " +
                             std::to_string(params_->search.num_beams) + ". Set num_beams to 1.");
  }

  SpeechState::SetExtraInputs(extra_inputs, num_audio_tokens);

  // audio_sizes holds the decoder tokens each clip contributes; its sum is num_audio_tokens.
  tokens_per_clip_.clear();
  for (const auto& input : extra_inputs) {
    if (input.name == model_.config_->model.speech.inputs.audio_sizes) {
      const auto info = input.tensor->ort_tensor_->GetTensorTypeAndShapeInfo();
      const int64_t* sizes = input.tensor->ort_tensor_->GetTensorData<int64_t>();
      tokens_per_clip_.assign(sizes, sizes + info->GetElementCount());
      break;
    }
  }
}

Lfm2AudioSpeechState::SpeechBindings Lfm2AudioSpeechState::ResolveBindings() const {
  SpeechBindings bindings;
  bindings.mel_index = FindInput(model_.config_->model.speech.inputs.audio_embeds);
  bindings.lengths_index = FindInput(model_.config_->model.speech.inputs.audio_lengths);
  bindings.features_index = FindOutput(model_.config_->model.speech.outputs.audio_features);

  const auto mel_info = inputs_[bindings.mel_index]->GetTensorTypeAndShapeInfo();
  const auto mel_shape = mel_info->GetShape();  // [num_clips, longest_clip, num_mels]
  if (mel_shape.size() != 3) {
    throw std::runtime_error("Lfm2AudioSpeechState: expected a 3D [num_clips, num_frames, num_mels] mel tensor, got rank " +
                             std::to_string(mel_shape.size()) + ".");
  }
  bindings.num_clips = mel_shape[0];
  bindings.longest_clip = mel_shape[1];
  bindings.num_mels = mel_shape[2];
  bindings.mel_type = mel_info->GetElementType();

  if (bindings.num_clips != static_cast<int64_t>(tokens_per_clip_.size())) {
    throw std::runtime_error("Lfm2AudioSpeechState: the mel tensor holds " + std::to_string(bindings.num_clips) +
                             " clips but audio_sizes has " + std::to_string(tokens_per_clip_.size()) + " entries.");
  }
  const auto lengths_info = inputs_[bindings.lengths_index]->GetTensorTypeAndShapeInfo();
  if (static_cast<int64_t>(lengths_info->GetElementCount()) != bindings.num_clips) {
    throw std::runtime_error("Lfm2AudioSpeechState: the mel tensor holds " + std::to_string(bindings.num_clips) +
                             " clips but " + model_.config_->model.speech.inputs.audio_lengths + " has " +
                             std::to_string(lengths_info->GetElementCount()) + " entries.");
  }

  const auto features_info = outputs_[bindings.features_index]->GetTensorTypeAndShapeInfo();
  const auto features_shape = features_info->GetShape();  // [1, num_audio_tokens, hidden_size]
  bindings.features_type = features_info->GetElementType();
  bindings.hidden_size = features_shape.back();
  return bindings;
}

std::unique_ptr<OrtValue> Lfm2AudioSpeechState::RunClip(const SpeechBindings& bindings, int64_t index,
                                                        int64_t num_frames, int64_t valid_frames) {
  const size_t mel_element_size = Ort::SizeOf(bindings.mel_type);
  const size_t clip_stride = static_cast<size_t>(bindings.longest_clip * bindings.num_mels) * mel_element_size;
  const auto* mel_data = static_cast<const uint8_t*>(inputs_[bindings.mel_index]->GetTensorRawData());

  auto clip_mel = OrtValue::CreateTensor(Ort::Allocator::GetWithDefaultOptions(),
                                         std::vector<int64_t>{1, num_frames, bindings.num_mels}, bindings.mel_type);
  std::memcpy(clip_mel->GetTensorMutableRawData(), mel_data + static_cast<size_t>(index) * clip_stride,
              static_cast<size_t>(num_frames * bindings.num_mels) * mel_element_size);

  auto clip_length = OrtValue::CreateTensor<int64_t>(Ort::Allocator::GetWithDefaultOptions(), std::vector<int64_t>{1});
  clip_length->GetTensorMutableData<int64_t>()[0] = valid_frames;

  auto clip_features = OrtValue::CreateTensor(
      p_session_device_->GetAllocator(),
      std::vector<int64_t>{1, tokens_per_clip_[static_cast<size_t>(index)], bindings.hidden_size},
      bindings.features_type);

  OrtValue* mel_batch = inputs_[bindings.mel_index];
  OrtValue* lengths = inputs_[bindings.lengths_index];
  OrtValue* features = outputs_[bindings.features_index];
  inputs_[bindings.mel_index] = clip_mel.get();
  inputs_[bindings.lengths_index] = clip_length.get();
  outputs_[bindings.features_index] = clip_features.get();
  State::Run(*model_.speech_session_);
  inputs_[bindings.mel_index] = mel_batch;
  inputs_[bindings.lengths_index] = lengths;
  outputs_[bindings.features_index] = features;

  return clip_features;
}

DeviceSpan<float> Lfm2AudioSpeechState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.speech.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.speech.run_options.value());
  }
  // A single clip fills the whole mel tensor and the whole feature buffer; run it as it stands.
  if (tokens_per_clip_.size() <= 1) {
    State::Run(*model_.speech_session_);
    return {};
  }

  const SpeechBindings bindings = ResolveBindings();
  const int64_t* frames_per_clip = inputs_[bindings.lengths_index]->GetTensorData<int64_t>();
  auto features_bytes = ByteWrapTensor(*p_session_device_, *outputs_[bindings.features_index]);
  const size_t feature_row_bytes = static_cast<size_t>(bindings.hidden_size) * Ort::SizeOf(bindings.features_type);
  size_t destination = 0;

  // The published encoder export is traced for one clip (its subsampling mask cannot broadcast over
  // a batch), so run it once per clip on that clip's own frames — which also keeps the padding out
  // of the encoder entirely — and concatenate the results in clip order.
  for (int64_t clip = 0; clip < bindings.num_clips; ++clip) {
    const int64_t valid_frames = frames_per_clip[clip];
    const int64_t num_frames = (valid_frames + frame_multiple_ - 1) / frame_multiple_ * frame_multiple_;
    if (valid_frames <= 0 || num_frames > bindings.longest_clip) {
      std::string message = "Lfm2AudioSpeechState: clip " + std::to_string(clip) + " reports " +
                            std::to_string(valid_frames) + " mel frames, outside the 1.." +
                            std::to_string(bindings.longest_clip) + " the mel tensor holds";
      if (frame_multiple_ > 1) {
        message += " (" + std::to_string(num_frames) + " after padding to whole " +
                   std::to_string(frame_multiple_) + "-frame chunks)";
      }
      throw std::runtime_error(message + ".");
    }

    auto clip_features = RunClip(bindings, clip, num_frames, valid_frames);
    const size_t clip_bytes = static_cast<size_t>(tokens_per_clip_[static_cast<size_t>(clip)]) * feature_row_bytes;
    features_bytes.subspan(destination, clip_bytes).CopyFrom(ByteWrapTensor(*p_session_device_, *clip_features));
    destination += clip_bytes;
  }
  return {};
}

size_t Lfm2AudioSpeechState::FindInput(const std::string& name) const {
  for (size_t i = 0; i < input_names_.size(); ++i) {
    if (name == input_names_[i]) return i;
  }
  throw std::runtime_error("Lfm2AudioSpeechState: speech input \"" + name + "\" is not bound.");
}

size_t Lfm2AudioSpeechState::FindOutput(const std::string& name) const {
  for (size_t i = 0; i < output_names_.size(); ++i) {
    if (name == output_names_[i]) return i;
  }
  throw std::runtime_error("Lfm2AudioSpeechState: speech output \"" + name + "\" is not bound.");
}

DeviceSpan<float> NemotronOmniSpeechState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.speech.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.speech.run_options.value());
  }
  // After the configured run options, which may name a graph of their own. See NemotronOmniVisionState::Run.
  run_options_->AddConfigEntry("gpu_graph_id", "-1");
  State::Run(*model_.speech_session_);
  return {};
}

std::unique_ptr<SpeechState> CreateSpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params) {
  if (model.config_->model.type == "nemotron_h_omni") {
    return std::make_unique<NemotronOmniSpeechState>(model, params);
  }
  if (model.config_->model.type == "lfm2_audio") {
    return std::make_unique<Lfm2AudioSpeechState>(model, params);
  }
  if (model.config_->model.type == "lfm3_audio") {
    return std::make_unique<Lfm3AudioSpeechState>(model, params);
  }
  if (model.config_->model.type == "qwen3_asr") {
    // The Qwen3-ASR encoder runs its convolutions on whole chunks of mel frames.
    return std::make_unique<Lfm2AudioSpeechState>(model, params, kQwen3AsrChunkFrames);
  }
  return std::make_unique<SpeechState>(model, params);
}

EmbeddingState::EmbeddingState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.embedding_device_},
      model_{model} {
  input_ids_.Add();
  inputs_embeds_.Add();

  // Gemma4: embedding model produces per_layer_inputs alongside inputs_embeds
  if (!model_.config_->model.embedding.outputs.per_layer_inputs.empty()) {
    auto shape = model_.session_info_.GetOutputShape(model_.config_->model.embedding.outputs.per_layer_inputs);
    int64_t per_layer_dim = shape.size() >= 3 ? shape.back() : 0;
    int64_t per_layer_count = shape.size() >= 4 ? shape[shape.size() - 2] : 0;
    per_layer_inputs_ = std::make_unique<Embeddings>(*this, Embeddings::Mode::Output,
                                                     model_.config_->model.embedding.outputs.per_layer_inputs,
                                                     per_layer_dim, per_layer_count);
    per_layer_inputs_->Add();
  }
}

void EmbeddingState::SetExtraInputs(const int64_t num_images, const int64_t num_image_tokens, const int64_t num_audio_tokens) {
  num_image_tokens_ = num_image_tokens;
  num_audio_tokens_ = num_audio_tokens;

  if (model_.vision_session_) {
    image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,  // Optional model input
                                                           model_.config_->model.embedding.inputs.image_features,
                                                           num_images, num_image_tokens_);
    image_features_->Add();
  } else if (FindDeclaredInput(*model_.embedding_session_, model_.config_->model.embedding.inputs.image_features)) {
    // Asked of the embedding graph itself: session_info_ also lists the inputs of the other
    // graphs, and one of them declaring this name would bind an input this graph does not have.
    image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,
                                                           model_.config_->model.embedding.inputs.image_features,
                                                           num_images, 0);
    image_features_->Add();
    image_features_->AllocateEmptyFeatures();
  }
  if (model_.speech_session_) {
    audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,  // Optional model input
                                                           model_.config_->model.embedding.inputs.audio_features,
                                                           -1, num_audio_tokens_);
    audio_features_->Add();
  } else if (model_.session_info_.HasInput(model_.config_->model.embedding.inputs.audio_features)) {
    // No speech session, but embedding model requires audio_features — provide empty tensor with shape (0, hidden_size)
    audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,
                                                           model_.config_->model.embedding.inputs.audio_features,
                                                           -1, 0);
    audio_features_->Add();
    // Pre-allocate an empty tensor since there's no speech session to provide one via ReuseFeaturesBuffer
    audio_features_->AllocateEmptyFeatures();
  }
}

void EmbeddingState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, bool is_prompt) {
  input_ids_.Update(next_tokens);
  if (image_features_) image_features_->Update(is_prompt);
  if (audio_features_) audio_features_->Update(is_prompt);
}

DeviceSpan<float> EmbeddingState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.embedding.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.embedding.run_options.value());
  }
  // The run rewrites the host mirrors, which the last uploads may still be reading.
  inputs_embeds_.WaitForUpload();
  if (per_layer_inputs_) per_layer_inputs_->WaitForUpload();
  State::Run(*model_.embedding_session_);

  // No-ops unless the decoder's buffers are on a device this session cannot write; then the
  // outputs went to those buffers' host mirrors, which must be uploaded.
  inputs_embeds_.CopyToConsumer();
  if (per_layer_inputs_) per_layer_inputs_->CopyToConsumer();

  return {};
}

DecoderState::DecoderState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      position_inputs_{model_.p_device_inputs_->CreatePositionInputs(*this, sequence_lengths, model_.config_->model.decoder.inputs.attention_mask)},
      kv_cache_{model_.p_device_kvcache_->CreateKeyValueCache(*this)},
      recurrent_state_{CreateRecurrentState(*this, /*graph_capture_variants_supported=*/true)},
      ple_state_{CreatePleState(*this)},
      indexer_cache_{CreateIndexerCache(*this)} {
  inputs_embeds_.Add();
  if (!model_.config_->model.engram.filename.empty()) {
    const auto engram_input_shape = model_.session_info_.GetInputShape(
        model_.config_->model.decoder.inputs.engram_embeddings);
    if (engram_input_shape.empty() || engram_input_shape.back() <= 0) {
      throw std::runtime_error("Decoder Engram input must have a static width");
    }
    engram_embeddings_ = std::make_unique<Embeddings>(
        *this, Embeddings::Mode::Input,
        model_.config_->model.decoder.inputs.engram_embeddings,
        engram_input_shape.back());
    engram_embeddings_->Add();
  }

  // Gemma4: decoder accepts per_layer_inputs from the embedding model
  if (!model_.config_->model.decoder.inputs.per_layer_inputs.empty()) {
    auto shape = model_.session_info_.GetInputShape(model_.config_->model.decoder.inputs.per_layer_inputs);
    int64_t per_layer_dim = shape.size() >= 3 ? shape.back() : 0;
    int64_t per_layer_count = shape.size() >= 4 ? shape[shape.size() - 2] : 0;
    per_layer_inputs_ = std::make_unique<Embeddings>(*this, Embeddings::Mode::Input,
                                                     model_.config_->model.decoder.inputs.per_layer_inputs,
                                                     per_layer_dim, per_layer_count);
    per_layer_inputs_->Add();
  }

  // Some multimodal decoders (e.g., Gemma4) require input_ids alongside inputs_embeds.
  // Use a decoder-only SessionInfo to avoid false positives: the combined session_info_
  // includes embedding session inputs (which always has input_ids), causing this check
  // to incorrectly fire for models like mistral3 whose decoder has no input_ids input.
  {
    SessionInfo decoder_only_info;
    decoder_only_info.Add(*model_.decoder_session_);
    if (decoder_only_info.HasInput(model_.config_->model.decoder.inputs.input_ids)) {
      decoder_input_ids_ = std::make_unique<DefaultInputIDs>(*this);
      decoder_input_ids_->Add();
    }
  }

  position_inputs_->Add();
  logits_.Add();
  if (kv_cache_)
    kv_cache_->Add();
  if (recurrent_state_)
    recurrent_state_->Add();
  if (ple_state_)
    ple_state_->Add();
  if (indexer_cache_)
    indexer_cache_->Add();
  if (!model_.config_->model.decoder.outputs.hidden_states.empty()) {
    hidden_states_output_ = std::make_unique<HiddenStatesOutputs>(*this);
    hidden_states_output_->Add();
  }
}

DeviceSpan<float> DecoderState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }

  const int seq_len = static_cast<int>(inputs_embeds_.GetShape()[1]);
  if (hidden_states_output_)
    hidden_states_output_->Update(seq_len);
  const bool graph_capture_this_run = params_->use_graph_capture && seq_len == 1 &&
                                      (!indexer_cache_ || !indexer_cache_->UsesHostSequenceLength());
  int graph_capture_variant = recurrent_state_ ? recurrent_state_->GraphCaptureVariant() : 0;
  if (ple_state_) {
    const int ple_graph_capture_variant = ple_state_->GraphCaptureVariant();
    if (recurrent_state_ && recurrent_state_->UsesGraphCaptureDoubleBuffer() &&
        graph_capture_variant != ple_graph_capture_variant)
      throw std::runtime_error("PLE and recurrent state graph-capture buffer variants are out of sync");
    graph_capture_variant = ple_graph_capture_variant;
  }

  if (recurrent_state_ && recurrent_state_->StateUpdateCaptureEnabled())
    graph_capture_variant += 2;
  const int graph_id = graph_capture_this_run && recurrent_state_ ? GraphIdForLength(seq_len, graph_capture_variant) : -1;
  if (graph_id > 0 && recurrent_state_ && recurrent_state_->ShouldFixUpGraphCapture(graph_id)) {
    recurrent_state_->SaveForGraphCapture();
    State::Run(*model_.decoder_session_, true, seq_len, graph_capture_variant);
    recurrent_state_->RestoreAfterGraphCapture(graph_id);
  }
  State::Run(*model_.decoder_session_, graph_capture_this_run, seq_len, graph_capture_variant);
  if (kv_cache_) kv_cache_->OnRunComplete();
  if (recurrent_state_) recurrent_state_->SetForwardLength(seq_len);
  if (ple_state_) ple_state_->SetForwardLength(seq_len);
  return logits_.Get();
}

bool DecoderState::SupportsPrefillChunking(bool has_multimodal_content) const {
  // Chunking slices the pre-computed embeddings along the sequence dimension, which is only
  // contiguous for a single sequence. Continuous decoding of position ids/attention mask in
  // DefaultPositionInputs is likewise restricted to a batch-beam size of one.
  if (params_->BatchBeamSize() != 1)
    return false;

  // DefaultPositionInputs produces position ids sequentially, so chunking is always safe.
  if (dynamic_cast<const DefaultPositionInputs*>(position_inputs_.get()) != nullptr)
    return true;

  // Qwen-VL's 3D mRoPE position ids diverge from sequential positions only when vision/audio
  // content shifts the rope deltas. A text-only prompt reduces to sequential positions, so
  // chunking is safe; with multimodal content the ids must be produced in a single full pass.
  if (dynamic_cast<const Qwen2VLPositionInputs*>(position_inputs_.get()) != nullptr)
    return !has_multimodal_content;

  // Any other position-input type (e.g. WindowedPositionInputs) keeps the conservative
  // single-pass prefill behavior.
  return false;
}

void DecoderState::PrepareEmbeddingsForPrefill(size_t new_length) {
  // Allocate the embeddings buffers for the whole prompt. The embedding model writes into these
  // buffers in one run; the decoder then consumes them chunk by chunk.
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

DeviceSpan<float> DecoderState::RunPrefillWithChunking(int current_length, DeviceSpan<int32_t>& next_tokens,
                                                       DeviceSpan<int32_t> next_indices, size_t chunk_size,
                                                       EngramState* engram_state) {
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }

  const size_t num_tokens = next_tokens.size();
  size_t processed_tokens = 0;
  int length = current_length - static_cast<int>(num_tokens);
  std::future<void> next_engram;

  while (processed_tokens < num_tokens) {
    const size_t current_chunk_size = std::min(chunk_size, num_tokens - processed_tokens);
    auto chunk_tokens = next_tokens.subspan(processed_tokens, current_chunk_size);
    length += static_cast<int>(current_chunk_size);

    if (next_engram.valid()) {
      next_engram.get();
    } else if (engram_state) {
      engram_state->UpdateInputsOutputs(chunk_tokens);
      engram_state->Run(length, chunk_tokens, next_indices);
    }

    if (decoder_input_ids_) decoder_input_ids_->Update(chunk_tokens);
    position_inputs_->Update(chunk_tokens, length, static_cast<int>(current_chunk_size));
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, /*is_prefill=*/true, current_chunk_size);
    kv_cache_->Prepare(next_indices, length, next_kv_width);
    if (recurrent_state_)
      recurrent_state_->Update();
    if (ple_state_)
      ple_state_->Update();
    if (indexer_cache_)
      indexer_cache_->Update(next_indices, length, static_cast<int>(current_chunk_size));
    logits_.Update(chunk_tokens, current_chunk_size);
    if (hidden_states_output_)
      hidden_states_output_->Update(static_cast<int>(current_chunk_size));
    if (engram_state) {
      engram_embeddings_->UpdateSequenceLength(current_chunk_size);
      engram_state->CopyEmbeddingsTo(*engram_embeddings_);
    }

    // Feed only this chunk's slice of the pre-computed embeddings to the decoder.
    inputs_embeds_.UseChunkView(processed_tokens, current_chunk_size);
    if (per_layer_inputs_) per_layer_inputs_->UseChunkView(processed_tokens, current_chunk_size);

    const size_t next_offset = processed_tokens + current_chunk_size;
    if (engram_state && next_offset < num_tokens) {
      const size_t next_chunk_size = std::min(chunk_size, num_tokens - next_offset);
      auto next_chunk_tokens = next_tokens.subspan(next_offset, next_chunk_size);
      const int next_length = length + static_cast<int>(next_chunk_size);
      next_engram = std::async(
          std::launch::async,
          [engram_state, next_chunk_tokens, next_indices, next_length]() mutable {
            engram_state->UpdateInputsOutputs(next_chunk_tokens);
            engram_state->Run(next_length, next_chunk_tokens, next_indices);
          });
    }

    // Graph capture is disabled during prefill chunking.
    State::Run(*model_.decoder_session_, /*graph_capture_this_run=*/false);
    if (kv_cache_) kv_cache_->OnRunComplete();

    processed_tokens += current_chunk_size;
  }

  inputs_embeds_.RestoreFullView();
  if (per_layer_inputs_) per_layer_inputs_->RestoreFullView();

  // Logits of the last chunk contain the logits for the last prompt token.
  return logits_.Get();
}

void DecoderState::ValidateRewindTo(size_t index) const {
  if (indexer_cache_) indexer_cache_->ValidateRewindTo(index);
  if (recurrent_state_) recurrent_state_->ValidateRewindTo(index);
  if (ple_state_) ple_state_->ValidateRewindTo(index);
}

void DecoderState::RewindTo(size_t index) {
  ValidateRewindTo(index);
  position_inputs_->RewindTo(index);
  if (kv_cache_)
    kv_cache_->RewindTo(index);
  if (recurrent_state_)
    recurrent_state_->RewindTo(index);
  if (ple_state_)
    ple_state_->RewindTo(index);
  if (indexer_cache_)
    indexer_cache_->RewindTo(index);
}

void DecoderState::SnapshotState(size_t position) {
  if (recurrent_state_)
    recurrent_state_->Snapshot(position);
  if (ple_state_)
    ple_state_->Snapshot(position);
  if (indexer_cache_)
    indexer_cache_->Snapshot(position);
}

bool DecoderState::HasCroppableRecurrentState() const {
  return recurrent_state_ && recurrent_state_->IsWindowed() &&
         !ple_state_ &&
         (!indexer_cache_ || indexer_cache_->HasStateUpdates());
}

int64_t DecoderState::RecurrentStateWindow() const {
  return recurrent_state_ ? recurrent_state_->StateWindow() : 1;
}

void DecoderState::ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
  (void)new_length;
  if (recurrent_state_) recurrent_state_->ValidateCropPosition(recurrent_position);
  if (ple_state_) ple_state_->ValidateCropPosition(recurrent_position);
  if (indexer_cache_) indexer_cache_->ValidateAcceptedPrefix(recurrent_position + 1);
}

void DecoderState::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ValidateCropToAccepted(new_length, recurrent_position);
  position_inputs_->RewindTo(new_length);
  if (kv_cache_)
    kv_cache_->RewindTo(new_length);
  if (recurrent_state_)
    recurrent_state_->CropToPosition(recurrent_position);
  if (ple_state_)
    ple_state_->CropToPosition(recurrent_position);
  if (indexer_cache_)
    indexer_cache_->CommitAcceptedPrefix(recurrent_position + 1);
}

void DecoderState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int total_length,
                                       DeviceSpan<int32_t> beam_indices, bool is_prefill) {
  int batch_size = static_cast<int>(inputs_embeds_.GetShape()[0]);
  size_t new_length = next_tokens.size() / batch_size;
  if (decoder_input_ids_) decoder_input_ids_->Update(next_tokens);
  position_inputs_->Update(next_tokens, total_length, static_cast<int>(new_length));
  if (kv_cache_) {
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, is_prefill, new_length);
    kv_cache_->Prepare(beam_indices, total_length, next_kv_width);
  }
  if (recurrent_state_)
    recurrent_state_->Update();
  if (ple_state_)
    ple_state_->Update();
  if (indexer_cache_)
    indexer_cache_->Update(beam_indices, total_length, static_cast<int>(new_length));
  logits_.Update(next_tokens, new_length);
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (engram_embeddings_) engram_embeddings_->UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

// Overload for pipeline to call
void DecoderState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int total_length,
                                       DeviceSpan<int32_t> beam_indices, size_t new_length,
                                       bool is_prefill) {
  if (decoder_input_ids_) decoder_input_ids_->Update(next_tokens);
  if (kv_cache_) {
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, is_prefill, new_length);
    kv_cache_->Prepare(beam_indices, total_length, next_kv_width);
  }
  if (recurrent_state_)
    recurrent_state_->Update();
  if (ple_state_)
    ple_state_->Update();
  if (indexer_cache_)
    indexer_cache_->Update(beam_indices, total_length, static_cast<int>(new_length));
  logits_.Update(next_tokens, new_length);
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (engram_embeddings_) engram_embeddings_->UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

MultiModalPipelineState::MultiModalPipelineState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      adapters_{std::make_shared<Adapters>(&model_)} {
  if (model_.config_->model.type == "llava" && params.search.num_beams > 1) {
    throw std::runtime_error("llava does not support beam search (num_beams > 1); got num_beams " +
                             std::to_string(params.search.num_beams) + ".");
  }
  if (model_.vision_session_) {
    vision_state_ = CreateVisionState(model_, params);
  }
  if (model_.speech_session_) {
    speech_state_ = CreateSpeechState(model_, params);
  }
  embedding_state_ = std::make_unique<EmbeddingState>(model, params);
  if (model_.engram_session_) {
    engram_state_ = std::make_unique<EngramState>(model, *model.engram_session_, params);
  }
  decoder_state_ = std::make_unique<DecoderState>(model_, sequence_lengths, params);
  if (model_.depthformer_session_) {
    audio_output_ = std::make_unique<Lfm2AudioOutput>(model_, params);
  }

  if (vision_state_ != nullptr && model_.config_->model.vision.adapter_filename.has_value() && num_image_tokens_ > 0) {
    const auto lora_adapter = (model_.config_->config_path / fs::path(*model_.config_->model.vision.adapter_filename)).string();
    adapters_->LoadAdapter(lora_adapter.c_str(), vision_adapter_name_);
    decoder_state_->SetActiveAdapter(adapters_.get(), vision_adapter_name_);
  } else if (speech_state_ != nullptr && model_.config_->model.speech.adapter_filename.has_value() && num_audio_tokens_ > 0) {
    const auto lora_adapter = (model_.config_->config_path / fs::path(*model_.config_->model.speech.adapter_filename)).string();
    adapters_->LoadAdapter(lora_adapter.c_str(), speech_adapter_name_);
    decoder_state_->SetActiveAdapter(adapters_.get(), speech_adapter_name_);
  }
}

bool MultiModalPipelineState::BindNamedInputs(const Tensor* input_ids, const std::vector<ExtraInput>& extra_inputs) {
  // Nothing is bound here. The generator calls this while it can still drop the inputs of a call
  // that throws, so this is where a nemotron_h_omni request is checked; SetExtraInputs binds it
  // afterwards. Later turns carry no media and are not a request of their own.
  if (model_.config_->model.type == "nemotron_h_omni" && !extra_inputs_set_) {
    const auto counts = ValidateNemotronOmniInputs(model_, *params_, extra_inputs);
    if (input_ids && input_ids->ort_tensor_) {
      CheckNemotronOmniPlaceholders(
          model_, {input_ids->ort_tensor_->GetTensorData<int32_t>(), input_ids->GetElementCount()}, counts);
      prompt_checked_ = true;
    } else if (counts.image > 0 || counts.audio > 0) {
      // A prompt that came later would be in the generator's sequence before it could be checked
      // against these counts, and a generator cannot drop a prompt that is refused there.
      throw std::runtime_error(
          "nemotron_h_omni: image, video or audio input came without input_ids. Pass the prompt as input_ids in "
          "the same SetInputs call, so that it is checked against the media before either is kept.");
    }
  }
  return false;
}

void MultiModalPipelineState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  if (model_.config_->model.type == "nemotron_h_omni") {
    const auto counts = ValidateNemotronOmniInputs(model_, *params_, extra_inputs);
    // Media set on the generator one tensor at a time reaches this state with the first tokens,
    // which the generator adds to its sequence before they can be checked against it.
    if ((counts.image > 0 || counts.audio > 0) && !prompt_checked_) {
      throw std::runtime_error(
          "nemotron_h_omni: the prompt of a request with image, video or audio input has to be passed to "
          "SetInputs as input_ids, where it is checked against the media before it is added. No token was added.");
    }
  }
  extra_inputs_set_ = true;
  num_image_tokens_ = GetNumImageTokens(extra_inputs);
  num_audio_tokens_ = GetNumAudioTokens(extra_inputs, model_.config_->model.speech.inputs.audio_sizes);
  num_images_ = GetImageFeatureBatchSize(extra_inputs, model_.config_->model.vision.inputs.pixel_values);

  if (model_.vision_session_) {
    vision_state_->SetExtraInputs(extra_inputs, num_images_, num_image_tokens_);
  }
  if (model_.speech_session_) {
    speech_state_->SetExtraInputs(extra_inputs, num_audio_tokens_);
  }
  embedding_state_->SetExtraInputs(num_images_, num_image_tokens_, num_audio_tokens_);
  // Set the grid tensors for Qwen2-VL if present
  if (auto* qwen_pos_inputs = dynamic_cast<Qwen2VLPositionInputs*>(decoder_state_->position_inputs_.get())) {
    std::shared_ptr<Tensor> img_grid, vid_grid, sec_grid;

    for (const auto& input : extra_inputs) {
      if (input.name == Config::Defaults::ImageGridThwName) {
        img_grid = input.tensor;
      } else if (input.name == "video_grid_thw") {
        vid_grid = input.tensor;
      } else if (input.name == "second_per_grid_ts") {
        sec_grid = input.tensor;
      }
    }

    if (img_grid || vid_grid) {
      qwen_pos_inputs->SetGridTensors(img_grid, vid_grid, sec_grid);
    }
  }
}

void MultiModalPipelineState::SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) {
  decoder_state_->SetActiveAdapter(adapters, adapter_name);
}

DeviceSpan<float> MultiModalPipelineState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  // Pipeline state defines the pipeline of the execution of the models
  // Prompt stage:
  //   - pixel_values, [image_attention_mask], image_sizes -> |vision_model| -> image_features
  //   - audio_embeds, audio_sizes, audio_projection_mode -> |audio_model| -> audio_features
  //   - input_ids, image_features, audio_features -> |embeddings_model| -> inputs_embeds
  //   - inputs_embeds -> |decoder_model| -> logits
  // Generation stage:
  //   - input_ids, image_features, audio_features -> |embeddings_model| -> inputs_embeds
  //   - inputs_embeds -> |decoder_model| -> logits

  // A prompt that came with SetInputs was checked there, before it was kept, and a request with
  // media has to come that way. Text that comes through AppendTokens is first seen here: it has
  // no feature rows, so a placeholder in it is an error. It is in the generator's sequence by now.
  if (is_prompt_ && model_.config_->model.type == "nemotron_h_omni") {
    CheckNemotronOmniPlaceholders(model_, next_tokens.CopyDeviceToCpu(), {num_image_tokens_, num_audio_tokens_});
  }

  // A frame sampled for logits the generator discards would have no placeholder in the sequence.
  const bool sample_audio = !std::exchange(discard_next_logits_, false) && audio_output_;
  const bool new_turn = std::exchange(new_turn_, false);
  const bool is_prefill = std::exchange(prefill_pending_, false) || is_prompt_ || new_turn;
  if (audio_output_) {
    audio_output_->BeginStep(next_tokens, is_prompt_ || new_turn);
  }
  embedding_state_->UpdateInputsOutputs(next_tokens, is_prompt_);

  // Prefill chunking (search.chunk_size): during the prompt stage the decoder can process the
  // prompt embeddings in several smaller runs to bound peak memory usage.
  const size_t num_tokens = next_tokens.size();
  auto chunk_size = params_->search.chunk_size.value_or(0);
  const bool has_multimodal_content = num_image_tokens_ != 0 || num_audio_tokens_ != 0;
  const bool chunk_prefill =
      is_prompt_ && chunk_size > 0 && num_tokens > chunk_size &&
      decoder_state_->SupportsPrefillChunking(has_multimodal_content);

  if (chunk_prefill) {
    decoder_state_->PrepareEmbeddingsForPrefill(num_tokens);
  } else {
    decoder_state_->UpdateInputsOutputs(next_tokens, current_length, next_indices, is_prefill);
    if (engram_state_) {
      engram_state_->UpdateInputsOutputs(next_tokens);
    }
  }

  if (is_prompt_) {
    if (num_image_tokens_ > 0 && vision_state_) {
      vision_state_->Run(current_length, next_tokens, next_indices);
    }
    if (num_audio_tokens_ > 0 && speech_state_) {
      speech_state_->Run(current_length, next_tokens, next_indices);
    }
    if (vision_state_ && num_image_tokens_ > 0) {
      embedding_state_->image_features_->ReuseFeaturesBuffer(*vision_state_->image_features_);
    } else if (embedding_state_->image_features_) {
      embedding_state_->image_features_->AllocateEmptyFeatures();
    }
    if (speech_state_ && num_audio_tokens_ > 0) {
      // Reshape speech output from 3D [B, T, hidden] to 2D [B*T, hidden]
      // to match embedding model's expected 2D audio_features input rank.
      auto& speech_shape = speech_state_->audio_features_->GetShape();
      if (speech_shape.size() == 3) {
        speech_state_->audio_features_->ReshapeFeatures(
            {speech_shape[0] * speech_shape[1], speech_shape[2]});
      }
      embedding_state_->audio_features_->ReuseFeaturesBuffer(*speech_state_->audio_features_);
    } else if (embedding_state_->audio_features_) {
      // No audio: provide empty 2D tensor [0, hidden_size] for the embedding model
      embedding_state_->audio_features_->AllocateEmptyFeatures();
    }
    embedding_state_->inputs_embeds_.ReuseEmbeddingsBuffer(decoder_state_->inputs_embeds_);
    if (embedding_state_->per_layer_inputs_ && decoder_state_->per_layer_inputs_) {
      embedding_state_->per_layer_inputs_->ReuseEmbeddingsBuffer(*decoder_state_->per_layer_inputs_);
    }
    embedding_state_->Run(current_length, next_tokens, next_indices);
    if (engram_state_) {
      if (!chunk_prefill) {
        engram_state_->Run(current_length, next_tokens, next_indices);
        engram_state_->CopyEmbeddingsTo(*decoder_state_->engram_embeddings_);
      }
    }

    auto logits = chunk_prefill
                      ? decoder_state_->RunPrefillWithChunking(
                            current_length, next_tokens, next_indices, chunk_size,
                            engram_state_.get())
                      : decoder_state_->Run(current_length, next_tokens, next_indices);

    is_prompt_ = false;
    if (vision_state_) vision_state_.reset();  // The vision state is no longer needed in generation stage
    if (speech_state_) speech_state_.reset();  // The speech state is no longer needed in generation stage

    return sample_audio ? SampleAudioOrText(logits) : logits;
  }

  embedding_state_->inputs_embeds_.ReuseEmbeddingsBuffer(decoder_state_->inputs_embeds_);
  if (embedding_state_->per_layer_inputs_ && decoder_state_->per_layer_inputs_) {
    embedding_state_->per_layer_inputs_->ReuseEmbeddingsBuffer(*decoder_state_->per_layer_inputs_);
  }
  if (audio_output_ && audio_output_->HasPendingFrame()) {
    // The token is only the placeholder of the last audio frame: the decoder takes the frame itself,
    // and the embedding model would look for audio features to put in the placeholder's place.
    audio_output_->WritePendingFrame(*decoder_state_->inputs_embeds_.Get());
  } else {
    embedding_state_->Run(current_length, next_tokens, next_indices);
  }
  if (engram_state_) {
    engram_state_->Run(current_length, next_tokens, next_indices);
    engram_state_->CopyEmbeddingsTo(*decoder_state_->engram_embeddings_);
  }
  auto logits = decoder_state_->Run(current_length, next_tokens, next_indices);
  return sample_audio ? SampleAudioOrText(logits) : logits;
}

DeviceSpan<float> MultiModalPipelineState::SampleAudioOrText(DeviceSpan<float> logits) {
  if (!audio_output_->InAudio()) {
    return logits;
  }
  const std::string& configured = model_.config_->model.decoder.outputs.hidden_states;
  const std::string name = configured.empty() ? std::string(Config::Defaults::HiddenStatesName) : configured;
  OrtValue* hidden_states = decoder_state_->GetOutput(name.c_str());
  if (!hidden_states) {
    throw std::runtime_error("Speech output needs the decoder's \"" + name +
                             "\" output. Build the decoder with --extra_options include_hidden_states=true.");
  }
  return audio_output_->SampleFrame(*hidden_states);
}

void MultiModalPipelineState::ValidateRewindTo(size_t index) const {
  decoder_state_->ValidateRewindTo(index);
  if (engram_state_) engram_state_->ValidateRewindTo(index);
}

void MultiModalPipelineState::RewindTo(size_t index) {
  ValidateRewindTo(index);
  decoder_state_->RewindTo(index);
  if (engram_state_) engram_state_->RewindTo(index);
  if (index == 0) {
    is_prompt_ = true;
    num_images_ = 0;
    num_image_tokens_ = 0;
    num_audio_tokens_ = 0;
  }
}

void MultiModalPipelineState::SnapshotState(size_t position) {
  decoder_state_->SnapshotState(position);
  if (engram_state_) engram_state_->SnapshotState(position);
}

bool MultiModalPipelineState::HasCroppableRecurrentState() const {
  return decoder_state_->HasCroppableRecurrentState();
}

int64_t MultiModalPipelineState::RecurrentStateWindow() const {
  return decoder_state_->RecurrentStateWindow();
}

void MultiModalPipelineState::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ValidateCropToAccepted(new_length, recurrent_position);
  decoder_state_->CropToAccepted(new_length, recurrent_position);
  if (engram_state_) {
    engram_state_->CommitAcceptedPrefix(recurrent_position + 1);
  }
}

void MultiModalPipelineState::ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
  decoder_state_->ValidateCropToAccepted(new_length, recurrent_position);
  if (engram_state_) engram_state_->ValidateAcceptedPrefix(recurrent_position + 1);
}

OrtValue* MultiModalPipelineState::GetInput(const char* name) {
  if (vision_state_) {
    // Check if input name is in vision state's inputs
    for (size_t i = 0; i < vision_state_->input_names_.size(); i++) {
      if (std::strcmp(vision_state_->input_names_[i], name) == 0) {
        return vision_state_->inputs_[i];
      }
    }
  }

  if (speech_state_) {
    // Check if input name is in speech state's inputs
    for (size_t i = 0; i < speech_state_->input_names_.size(); i++) {
      if (std::strcmp(speech_state_->input_names_[i], name) == 0) {
        return speech_state_->inputs_[i];
      }
    }
  }

  // Check if input name is in embedding state's inputs
  for (size_t i = 0; i < embedding_state_->input_names_.size(); i++) {
    if (std::strcmp(embedding_state_->input_names_[i], name) == 0) {
      return embedding_state_->inputs_[i];
    }
  }

  // Check if input name is in decoder state's inputs
  for (size_t i = 0; i < decoder_state_->input_names_.size(); i++) {
    if (std::strcmp(decoder_state_->input_names_[i], name) == 0) {
      return decoder_state_->inputs_[i];
    }
  }

  return State::GetInput(name);
};

OrtValue* MultiModalPipelineState::GetOutput(const char* name) {
  if (audio_output_ && std::strcmp(name, "audio_codes") == 0) {
    return audio_output_->GetAudioCodes();
  }

  if (vision_state_) {
    // Check if output name is in vision state's outputs
    for (size_t i = 0; i < vision_state_->output_names_.size(); i++) {
      if (std::strcmp(vision_state_->output_names_[i], name) == 0) {
        return vision_state_->outputs_[i];
      }
    }
  }

  if (speech_state_) {
    // Check if output name is in speech state's outputs
    for (size_t i = 0; i < speech_state_->output_names_.size(); i++) {
      if (std::strcmp(speech_state_->output_names_[i], name) == 0) {
        return speech_state_->outputs_[i];
      }
    }
  }

  // Check if output name is in embedding state's outputs
  for (size_t i = 0; i < embedding_state_->output_names_.size(); i++) {
    if (std::strcmp(embedding_state_->output_names_[i], name) == 0) {
      return embedding_state_->outputs_[i];
    }
  }

  // Check if output name is in decoder state's outputs
  for (size_t i = 0; i < decoder_state_->output_names_.size(); i++) {
    if (std::strcmp(decoder_state_->output_names_[i], name) == 0) {
      return decoder_state_->outputs_[i];
    }
  }

  return State::GetOutput(name);
};

}  // namespace Generators
