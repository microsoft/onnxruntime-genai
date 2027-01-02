// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include <memory>
#include <stdexcept>
#include <utility>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include "span.h"
#include "ort_genai_c.h"
#include "generator/generators.h"
#include "models/model.h"
#include "models/session_options.h"
#include "constrained_logits_processor.h"
#include "runtime_settings.h"
#include "search.h"
#include "smartptrs.h"
#include "generator/mtp_generator.h"
#include "engine/engine.h"
#include "stop_string_matcher.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/postprocessing/asr_post_processor.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/preprocessing/processor.h"
#include "models/preprocessing/streaming_processor.h"
#include "models/nemotron_speech.h"
#include "models/parakeet.h"
#include "models/silero_vad.h"
#include "models/model_package.h"
#include "models/non_generative_session.h"
#include "telemetry/model_telemetry.h"
#include "telemetry/telemetry.h"
#include "dll_load_error.h"
#include "diffusion/diffusion_model.h"

namespace Generators {

struct Result {
  explicit Result(const char* what) : what_{what} {}
  std::string what_;
};

struct EngineEventBuffer {
  EngineEventBuffer(
      std::weak_ptr<Engine> bound_engine,
      const void* engine_identity,
      size_t capacity)
      : bound_engine{std::move(bound_engine)},
        engine_identity{engine_identity},
        events(capacity) {}

  void Invalidate() noexcept {
    for (size_t i = 0; i < count; ++i) {
      events[i] = {};
    }
    count = 0;
  }

  std::weak_ptr<Engine> bound_engine;
  const void* engine_identity{};
  std::vector<EngineEvent> events;
  size_t count{};
};

}  // namespace Generators

// Allocate a null terminated C string from a std::string
const char* AllocOgaString(const std::string& string) {
  auto length = string.length() + 1;
  auto cstr_buffer = std::make_unique<char[]>(length);
  memcpy(cstr_buffer.get(), string.c_str(), length);
  return cstr_buffer.release();
}

// This type can't be created or copied by value, only by pointer. It's used for the definitions below to ensure nobody
// accidentally creates/copies one of the types that happens to have a default constructor.
struct OgaAbstract {
  OgaAbstract() = delete;
  OgaAbstract(const OgaAbstract&) = delete;
  void operator=(const OgaAbstract&) = delete;
};

// As the Oga* types are just typedefs, we can use them as the actual types in the C API.
// We still need to cast from internal types to the external ones, but these definitions ensure that the types are correct.
// But do not use reinterpret_cast!
//
// IMPORTANT: Objects handed out through these opaque handles are actually allocated as their
// internal base type (see `ReturnUnique<OgaX>(std::make_unique<BaseX>(...))`). On some ABIs
// (notably MSVC without `__declspec(empty_bases)`), the multiple-inheritance with `OgaAbstract`
// makes `sizeof(OgaX) > sizeof(BaseX)`. If the corresponding `OgaDestroyX` function does
// `delete p` on the `OgaX*`, C++17 sized-delete will pass `sizeof(OgaX)` to the allocator while
// the object was actually allocated with `sizeof(BaseX)` — a new-delete-type-mismatch that
// corrupts heap metadata. Every `OgaDestroyX` below MUST therefore delete through the base type,
// i.e. `delete static_cast<BaseX*>(p)`, to match what was allocated.
struct OgaAdapters : Generators::Adapters, OgaAbstract {};
struct OgaAudios : Generators::Audios, OgaAbstract {};
struct OgaConfig : Generators::Config, OgaAbstract {};
struct OgaGenerator : Generators::Generator, OgaAbstract {};
struct OgaGeneratorParams : Generators::GeneratorParams, OgaAbstract {};
struct OgaMtpGenerator : Generators::MtpGenerator, OgaAbstract {};
struct OgaImages : Generators::Images, OgaAbstract {};
struct OgaDiffuser : Generators::Diffusion::Diffuser, OgaAbstract {};
struct OgaGeneratedImage : Generators::Diffusion::ImageResult, OgaAbstract {};
struct OgaModel : Generators::Model, OgaAbstract {};
struct OgaMultiModalProcessor : Generators::MultiModalProcessor, OgaAbstract {};
struct OgaNamedTensors : Generators::NamedTensors, OgaAbstract {};
struct OgaResult : Generators::Result, OgaAbstract {};
struct OgaRuntimeSettings : Generators::RuntimeSettings, OgaAbstract {};
struct OgaSequences : Generators::TokenSequences, OgaAbstract {};
struct OgaSpeculativeStats : Generators::SpeculativeStats, OgaAbstract {};
struct OgaStringArray : std::vector<std::string>, OgaAbstract {};
struct OgaTensor : Generators::Tensor, OgaAbstract {};
struct OgaTokenizer : Generators::Tokenizer, OgaAbstract {};
struct OgaTokenizerStream : Generators::TokenizerStream, OgaAbstract {};
struct OgaPostProcessor : Generators::PostProcessor, OgaAbstract {};
struct OgaASRPostProcessor : Generators::ASRPostProcessor, OgaAbstract {};
struct OgaASRPostProcessorResult : Generators::ASRPostProcessorResult, OgaAbstract {};
struct OgaASRPostProcessorTimestampResult : Generators::TimestampResult, OgaAbstract {};
struct OgaASRPostProcessorTimestampRecord : Generators::TimestampRecord, OgaAbstract {};
struct OgaEngine : Generators::Engine, OgaAbstract {};
struct OgaEngineCapabilities : Generators::EngineCapabilities, OgaAbstract {};
struct OgaEngineEvent : Generators::EngineEvent, OgaAbstract {};
struct OgaEngineEventBuffer : Generators::EngineEventBuffer, OgaAbstract {};
struct OgaRequest : Generators::Request, OgaAbstract {};
struct OgaRequestOptions : Generators::RequestOptions, OgaAbstract {};
struct OgaTurnOptions : Generators::TurnOptions, OgaAbstract {};
struct OgaTurnUsage : Generators::TurnUsage, OgaAbstract {};
struct OgaStreamingProcessor : Generators::StreamingProcessor, OgaAbstract {};

struct ImageGenerationOptions {
  std::string prompt;
  std::string negative_prompt;
  int32_t width{};
  int32_t height{};
  int32_t steps{};
  std::optional<float> guidance_scale;
  std::optional<uint64_t> seed;
  int32_t preview_interval{};
  std::optional<Generators::Diffusion::ImageInput> reference_image;
};

struct OgaImageGenerationOptions : ImageGenerationOptions, OgaAbstract {};

// Helper function to return a shared pointer as a raw pointer. It won't compile if the types are wrong.
// Exposed types that are internally owned by shared_ptrs inherit from ExternalRefCounted. Then we
// manage external C API ownership through ExternalAddRef/ExternalRelease. This function to return
// a value to an external C API owner does the ExternalAddRef, and the OgaDestroy* method has the
// corresponding ExternalRelease.
template <typename T, typename U>
T* ReturnShared(std::shared_ptr<U>& p) {
  p->ExternalAddRef();
  return static_cast<T*>(p.get());
}

template <typename T, typename U>
T* ReturnBorrowed(const std::shared_ptr<U>& p) {
  return static_cast<T*>(p.get());
}

// Helper function to return a unique pointer as a raw pointer. It won't compile if the types are wrong.
template <typename T, typename U>
T* ReturnUnique(std::unique_ptr<U> p) {
  return static_cast<T*>(p.release());
}

#define OGA_TRY try {
#define OGA_CATCH                                                                   \
  }                                                                                 \
  catch (const std::exception& e) {                                                 \
    return ReturnUnique<OgaResult>(std::make_unique<Generators::Result>(e.what())); \
  }

namespace {

OgaResult* OgaGenerator_GetInputOutput(const OgaGenerator* oga_generator, const char* name, bool is_input, OgaTensor** out) {
  OGA_TRY
  auto& generator = *reinterpret_cast<const Generators::Generator*>(oga_generator);
  auto* ortvalue = is_input ? generator.state_->GetInput(name) : generator.state_->GetOutput(name);
  if (ortvalue == nullptr)
    throw std::runtime_error(std::string("Generator ") + (is_input ? "input '" : "output '") + name + "' was not found.");

  auto type_info = ortvalue->GetTensorTypeAndShapeInfo();
  auto ortvalue_clone = OrtValue::CreateTensor(generator.model_->allocator_cpu_, type_info->GetShape(), type_info->GetElementType());

  // Copy data to ortvalue_clone
  bool is_cpu = ortvalue->GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU;
  auto tensor_span = Generators::ByteWrapTensor(is_cpu ? *Generators::GetDeviceInterface(Generators::DeviceType::CPU) : *generator.model_->p_device_, *ortvalue);
  auto copy_span = Generators::ByteWrapTensor(*Generators::GetDeviceInterface(Generators::DeviceType::CPU), *ortvalue_clone);
  copy_span.CopyFrom(tensor_span);

  auto tensor = std::make_shared<Generators::Tensor>(std::move(ortvalue_clone));
  *out = ReturnShared<OgaTensor>(tensor);
  return nullptr;
  OGA_CATCH
}

OgaFinishReason ToCFinishReason(
    Generators::GenerationFinishReason finish_reason) {
  using Generators::GenerationFinishReason;
  switch (finish_reason) {
    case GenerationFinishReason::None:
      return OgaFinishReason_None;
    case GenerationFinishReason::EosToken:
      return OgaFinishReason_Eos;
    case GenerationFinishReason::StopString:
      return OgaFinishReason_StopString;
    case GenerationFinishReason::TurnLimit:
      return OgaFinishReason_MaxGeneratedTokens;
    case GenerationFinishReason::ContextLimit:
      return OgaFinishReason_MaxSessionTokens;
    case GenerationFinishReason::Canceled:
      return OgaFinishReason_Cancelled;
    case GenerationFinishReason::Failed:
      return OgaFinishReason_Failed;
  }
  throw std::logic_error("Unknown generation finish reason.");
}

static_assert(sizeof(OgaFinishReason) == sizeof(uint32_t));
static_assert(sizeof(OgaEngineEventFlags) == sizeof(uint32_t));
static_assert(sizeof(OgaErrorCode) == sizeof(uint32_t));

}  // namespace

extern "C" {

void OGA_API_CALL OgaShutdown() {
  if (!Generators::GenAiTelemetry::IsDestroyed()) {
    Generators::GenAiTelemetry::Instance().Shutdown();
  }
  Generators::Shutdown();
}

void OGA_API_CALL OgaSetTelemetryEnabled(bool enabled) {
  if (!Generators::GenAiTelemetry::IsDestroyed()) {
    Generators::GenAiTelemetry::Instance().SetEnabled(enabled);
  }
}

const char* OGA_API_CALL OgaResultGetError(const OgaResult* result) {
  return result->what_.c_str();
}

OgaResult* OGA_API_CALL OgaSetLogBool(const char* name, bool value) {
  OGA_TRY
  Generators::SetLogBool(name, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSetLogString(const char* name, const char* value) {
  OGA_TRY
  // Turn nullptr into an empty std::string (nullptr directly will crash the std::string constructor)
  Generators::SetLogString(name, value ? value : std::string{});
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSetLogCallback(void (*callback)(const char* string, size_t length)) {
  OGA_TRY
  Generators::SetLogCallback(callback);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateSequences(OgaSequences** out) {
  OGA_TRY
  *out = ReturnUnique<OgaSequences>(std::make_unique<Generators::TokenSequences>());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaAppendTokenSequence(const int32_t* token_ptr, size_t token_cnt, OgaSequences* sequence) {
  OGA_TRY
  std::vector<int32_t> tmp(token_cnt);
  for (size_t i = 0; i < token_cnt; i++) {
    tmp[i] = token_ptr[i];
  }
  sequence->emplace_back(std::move(tmp));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaAppendTokenToSequence(int32_t token, OgaSequences* sequences, size_t sequence_index) {
  OGA_TRY
  if (sequence_index > sequences->size()) {
    throw std::runtime_error("sequence index out of bounds");
  }
  if (sequence_index == sequences->size()) {
    sequences->emplace_back();
  }

  sequences->at(sequence_index).push_back(token);

  return nullptr;
  OGA_CATCH
}

size_t OGA_API_CALL OgaSequencesCount(const OgaSequences* p) {
  return p->size();
}

size_t OGA_API_CALL OgaSequencesGetSequenceCount(const OgaSequences* p, size_t sequence) {
  if (sequence >= p->size()) {
    return 0;
  }
  return (*p)[sequence].size();
}

const int32_t* OGA_API_CALL OgaSequencesGetSequenceData(const OgaSequences* p, size_t sequence) {
  if (sequence >= p->size()) {
    return nullptr;
  }
  return (*p)[sequence].data();
}

OgaResult* OGA_API_CALL OgaLoadImage(const char* image_path, OgaImages** images) {
  OGA_TRY
  const std::vector<const char*> image_paths_vector{image_path};
  *images = ReturnUnique<OgaImages>(Generators::LoadImages(image_paths_vector));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadImages(const OgaStringArray* image_paths, OgaImages** images) {
  OGA_TRY
  std::vector<const char*> image_paths_vector_c;
  for (const auto& image_path : *image_paths)
    image_paths_vector_c.push_back(image_path.c_str());
  *images = ReturnUnique<OgaImages>(Generators::LoadImages(image_paths_vector_c));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadImagesFromBuffers(const void** image_data, const size_t* image_data_sizes, size_t count, OgaImages** images) {
  OGA_TRY
  *images = ReturnUnique<OgaImages>(Generators::LoadImagesFromBuffers(std::span<const void*>(image_data, count), std::span<const size_t>(image_data_sizes, count)));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadImagesFromPixels(const void** pixel_data, const size_t* pixel_data_sizes,
                                                const uint32_t* widths, const uint32_t* heights,
                                                const size_t* row_strides, size_t count, const char* pixel_format,
                                                OgaImages** images) {
  OGA_TRY
  if (!images)
    throw std::invalid_argument("images must not be null");
  *images = nullptr;
  if (!pixel_data || !pixel_data_sizes || !widths || !heights || !row_strides)
    throw std::invalid_argument("Pixel data, sizes, widths, heights and row strides must not be null");
  // Extensions checks the format name with the rest of the input.
  *images = ReturnUnique<OgaImages>(Generators::LoadImagesFromPixels(
      {pixel_data, count}, {pixel_data_sizes, count}, {widths, count}, {heights, count}, {row_strides, count},
      pixel_format));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadAudio(const char* audio_path, OgaAudios** audios) {
  OGA_TRY
  const std::vector<const char*> audio_paths_vector{audio_path};
  *audios = ReturnUnique<OgaAudios>(Generators::LoadAudios(audio_paths_vector));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadAudios(const OgaStringArray* audio_paths, OgaAudios** audios) {
  OGA_TRY
  std::vector<const char*> audio_paths_vector_c;
  for (const auto& audio_path : *audio_paths)
    audio_paths_vector_c.push_back(audio_path.c_str());
  *audios = ReturnUnique<OgaAudios>(Generators::LoadAudios(audio_paths_vector_c));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaLoadAudiosFromBuffers(const void** audio_data, const size_t* audio_data_sizes, size_t count, OgaAudios** audios) {
  OGA_TRY
  *audios = ReturnUnique<OgaAudios>(Generators::LoadAudiosFromBuffers(std::span<const void*>(audio_data, count), std::span<const size_t>(audio_data_sizes, count)));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateRuntimeSettings(OgaRuntimeSettings** out) {
  OGA_TRY
  *out = ReturnUnique<OgaRuntimeSettings>(Generators::CreateRuntimeSettings());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateModelWithRuntimeSettings(const char* config_path, const OgaRuntimeSettings* settings, OgaModel** out) {
  OGA_TRY
  auto model = Generators::CreateModelWithTelemetry(
      [&] { return Generators::CreateModel(Generators::GetOrtEnv(), config_path, settings); });
  *out = ReturnShared<OgaModel>(model);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateConfig(const char* config_path, OgaConfig** out) {
  OGA_TRY
  auto config = Generators::CreateConfig(Generators::GetOrtEnv(), config_path);
  *out = ReturnUnique<OgaConfig>(std::move(config));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateNonGenerativeSession(
    const OgaConfig* config, OgaNonGenerativeSession** out) {
  OGA_TRY
  if (!out) {
    throw std::invalid_argument("out must not be null");
  }
  *out = nullptr;
  if (!config) {
    throw std::invalid_argument("config must not be null");
  }
  *out = Generators::CreateNonGenerativeSession(
      static_cast<const Generators::Config&>(*config));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyNonGenerativeSession(
    OgaNonGenerativeSession* session) {
  Generators::DestroyNonGenerativeSession(session);
}

OgaResult* OGA_API_CALL OgaNonGenerativeSessionRunJson(
    OgaNonGenerativeSession* session, const char* request,
    size_t request_length, const char** response) {
  OGA_TRY
  if (!session) {
    throw std::invalid_argument("session must not be null");
  }
  if (!request) {
    throw std::invalid_argument("request must not be null");
  }
  if (!response) {
    throw std::invalid_argument("response must not be null");
  }
  *response = nullptr;
  const auto result = Generators::RunNonGenerativeSessionJson(
      *session, std::string_view(request, request_length));
  auto output = std::make_unique<char[]>(result.size() + 1);
  std::memcpy(output.get(), result.c_str(), result.size() + 1);
  *response = output.release();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateConfigFromBuffer(const char* config_json,
                                                  size_t config_json_length,
                                                  OgaConfig** out) {
  OGA_TRY
  if (!out) {
    throw std::invalid_argument("Expected config JSON bytes and an output pointer.");
  }
  *out = nullptr;
  if (!config_json || config_json_length == 0) {
    throw std::invalid_argument("Expected config JSON bytes and an output pointer.");
  }
  auto config = std::make_unique<Generators::Config>(
      fs::path{"."}, std::string_view{},
      std::string_view{config_json, config_json_length});
  *out = ReturnUnique<OgaConfig>(std::move(config));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigAddExternalInitializerData(
    OgaConfig* config, const char* filename, const void* data, size_t length) {
  OGA_TRY
  if (!config || !config->memory_assets_only_ || !filename || !data || length == 0) {
    throw std::invalid_argument("Expected external initializer bytes and a memory-only config.");
  }
  const std::string name{filename};
  if (name.empty() || name == "." || name == ".." ||
      name.find_first_of("/\\:") != std::string::npos) {
    throw std::invalid_argument("External initializer name must be a flat relative asset name.");
  }
  if (!config->external_data_spans_
           .emplace(name, std::span<const std::byte>{
                              static_cast<const std::byte*>(data), length})
           .second) {
    throw std::invalid_argument("Duplicate external initializer asset: " + name);
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigSetTokenizerData(
    OgaConfig* config, const char* config_json, size_t config_length,
    const char* tokenizer_json, size_t tokenizer_length) {
  OGA_TRY
  if (!config || !config->memory_assets_only_ || !config_json || !tokenizer_json ||
      config_length == 0 || tokenizer_length == 0) {
    throw std::invalid_argument("Expected tokenizer JSON bytes and a memory-only config.");
  }
  config->tokenizer_memory_data_ =
      std::make_shared<const Generators::TokenizerMemoryData>(
          Generators::TokenizerMemoryData{
              std::string{config_json, config_length},
              std::string{tokenizer_json, tokenizer_length}});
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateConfigFromPackageEp(const char* config_path, const char* ep, OgaConfig** out) {
  OGA_TRY
  if (!Generators::IsModelPackage(fs::path{config_path})) {
    throw std::runtime_error(std::string("\"") + config_path +
                             "\" is not a model package. Use OgaCreateConfig for a flat model directory.");
  }
  auto config = Generators::CreateConfig(Generators::GetOrtEnv(), config_path, ep);
  *out = ReturnUnique<OgaConfig>(std::move(config));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigClearProviders(OgaConfig* config) {
  OGA_TRY
  Generators::ClearProviders(*config);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigAppendProvider(OgaConfig* config, const char* provider) {
  OGA_TRY
  Generators::SetProviderOption(*config, provider, {}, {});
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigSetProviderOption(OgaConfig* config, const char* provider, const char* key, const char* value) {
  OGA_TRY
  Generators::SetProviderOption(*config, provider, key, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigOverlay(OgaConfig* config, const char* json) {
  OGA_TRY
  Generators::OverlayConfig(*config, json);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigAddModelData(OgaConfig* config, const char* model_filename, const void* model_data, size_t model_data_length) {
  OGA_TRY
  if (model_data == nullptr || model_data_length == 0) {
    throw std::runtime_error("Expected a valid model data pointer and length. Received nullptr or zero length.");
  }

  const auto emplaced = config->model_data_spans_.emplace(model_filename, std::span<const std::byte>(static_cast<const std::byte*>(model_data), model_data_length));
  if (!emplaced.second) {
    throw std::runtime_error("Model data for '" + std::string(model_filename) +
                             "' was already added previously. "
                             "If you want to replace it, please remove it first.");
  }

  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigRemoveModelData(OgaConfig* config, const char* model_filename) {
  OGA_TRY
  auto it = config->model_data_spans_.find(model_filename);
  if (it == config->model_data_spans_.end()) {
    throw std::runtime_error("Model data for '" + std::string(model_filename) + "' was not found.");
  }
  config->model_data_spans_.erase(it);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigSetDecoderProviderOptionsHardwareDeviceType(OgaConfig* config, const char* provider, const char* hardware_device_type) {
  OGA_TRY
  Generators::SetDecoderProviderOptionsHardwareDeviceType(*config, provider, hardware_device_type);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigSetDecoderProviderOptionsHardwareDeviceId(OgaConfig* config, const char* provider, uint32_t hardware_device_id) {
  OGA_TRY
  Generators::SetDecoderProviderOptionsHardwareDeviceId(*config, provider, hardware_device_id);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigSetDecoderProviderOptionsHardwareVendorId(OgaConfig* config, const char* provider, uint32_t hardware_vendor_id) {
  OGA_TRY
  Generators::SetDecoderProviderOptionsHardwareVendorId(*config, provider, hardware_vendor_id);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigClearDecoderProviderOptionsHardwareDeviceType(OgaConfig* config, const char* provider) {
  OGA_TRY
  Generators::ClearDecoderProviderOptionsHardwareDeviceType(*config, provider);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigClearDecoderProviderOptionsHardwareDeviceId(OgaConfig* config, const char* provider) {
  OGA_TRY
  Generators::ClearDecoderProviderOptionsHardwareDeviceId(*config, provider);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaConfigClearDecoderProviderOptionsHardwareVendorId(OgaConfig* config, const char* provider) {
  OGA_TRY
  Generators::ClearDecoderProviderOptionsHardwareVendorId(*config, provider);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateModelFromConfig(const OgaConfig* config, OgaModel** out) {
  OGA_TRY
  auto model = Generators::CreateModelWithTelemetry([&] {
    auto config_copy = std::make_unique<Generators::Config>(*config);
    return Generators::CreateModel(Generators::GetOrtEnv(), std::move(config_copy));
  });
  *out = ReturnShared<OgaModel>(model);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateModel(const char* config_path, OgaModel** out) {
  return OgaCreateModelWithRuntimeSettings(config_path, nullptr, out);
}

OgaResult* OGA_API_CALL OgaModelGetType(const OgaModel* model, const char** out) {
  OGA_TRY
  *out = AllocOgaString(model->config_->model.type.c_str());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaModelGetDeviceType(const OgaModel* model, const char** out) {
  OGA_TRY
  *out = AllocOgaString(to_string(model->p_device_->GetType()));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateGeneratorParams(const OgaModel* model, OgaGeneratorParams** out) {
  OGA_TRY
  if (model->config_->diffusion)
    throw std::invalid_argument("Diffusion models do not support token generation. Create a diffuser instead.");
  auto params = std::make_shared<Generators::GeneratorParams>(*model);
  *out = ReturnShared<OgaGeneratorParams>(params);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaRuntimeSettingsSetHandle(OgaRuntimeSettings* settings, const char* handle_name, void* handle) {
  OGA_TRY
  settings->handles_[handle_name] = handle;
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsSetSearchNumber(OgaGeneratorParams* params, const char* name, double value) {
  OGA_TRY
  Generators::SetSearchNumber(params->search, name, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsSetSearchBool(OgaGeneratorParams* params, const char* name, bool value) {
  OGA_TRY
  Generators::SetSearchBool(params->search, name, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsSetGuidance(OgaGeneratorParams* params, const char* type, const char* data, bool enable_ff_tokens) {
  OGA_TRY
  params->SetGuidance(type, data, enable_ff_tokens);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsGetSearchNumber(const OgaGeneratorParams* params, const char* name, double* value) {
  OGA_TRY
  *value = params->GetSearchNumber(name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsGetSearchBool(const OgaGeneratorParams* params, const char* name, bool* value) {
  OGA_TRY
  *value = params->GetSearchBool(name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsSetSpeculativeNumber(OgaGeneratorParams* params, const char* name, double value) {
  OGA_TRY
  params->SetSpeculativeNumber(name, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsGetSpeculativeNumber(const OgaGeneratorParams* params, const char* name, double* value) {
  OGA_TRY
  *value = params->GetSpeculativeNumber(name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsSetSpeculativeBool(OgaGeneratorParams* params, const char* name, bool value) {
  OGA_TRY
  params->SetSpeculativeBool(name, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGeneratorParamsGetSpeculativeBool(const OgaGeneratorParams* params, const char* name, bool* value) {
  OGA_TRY
  *value = params->GetSpeculativeBool(name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaCreateGenerator(const OgaModel* model, const OgaGeneratorParams* params, OgaGenerator** out) {
  OGA_TRY
  *out = ReturnUnique<OgaGenerator>(CreateGenerator(*model, *params));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateMtpGenerator(const OgaModel* main_model, const OgaModel* mtp_model, const OgaGeneratorParams* params, OgaMtpGenerator** out) {
  OGA_TRY
  *out = ReturnUnique<OgaMtpGenerator>(std::make_unique<Generators::MtpGenerator>(*main_model, *mtp_model, *params));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaMtpGenerator_AppendTokens(OgaMtpGenerator* generator, const int32_t* input_ids, size_t input_ids_count) {
  OGA_TRY
  generator->AppendTokens(Generators::cpu_span<const int32_t>(input_ids, input_ids_count));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaMtpGenerator_GenerateNextToken(OgaMtpGenerator* generator) {
  OGA_TRY
  generator->GenerateNextToken();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaMtpGenerator_Reset(OgaMtpGenerator* generator) {
  OGA_TRY
  generator->Reset();
  return nullptr;
  OGA_CATCH
}

bool OGA_API_CALL OgaMtpGenerator_IsDone(const OgaMtpGenerator* generator) {
  return generator->IsDone();
}

size_t OGA_API_CALL OgaMtpGenerator_GetSequenceCount(const OgaMtpGenerator* generator) {
  return generator->GetSequence().size();
}

const int32_t* OGA_API_CALL OgaMtpGenerator_GetSequenceData(const OgaMtpGenerator* generator) {
  return generator->GetSequence().data();
}

size_t OGA_API_CALL OgaMtpGenerator_GetForwardCount(const OgaMtpGenerator* generator) {
  return generator->Forwards();
}

size_t OGA_API_CALL OgaMtpGenerator_GetAcceptCount(const OgaMtpGenerator* generator) {
  return generator->Accepts();
}

size_t OGA_API_CALL OgaMtpGenerator_GetTrialCount(const OgaMtpGenerator* generator) {
  return generator->Trials();
}

OgaResult* OGA_API_CALL OgaMtpGenerator_GetSpeculativeStats(
    const OgaMtpGenerator* generator, OgaSpeculativeStats** out) {
  OGA_TRY
  if (!out)
    throw std::invalid_argument("out must not be null.");
  *out = ReturnUnique<OgaSpeculativeStats>(
      std::make_unique<Generators::SpeculativeStats>(generator->GetSpeculativeStats()));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyMtpGenerator(OgaMtpGenerator* p) { delete static_cast<Generators::MtpGenerator*>(p); }

bool OGA_API_CALL OgaGenerator_IsDone(OgaGenerator* generator) {
  return generator->IsDone();
}

bool OGA_API_CALL OgaGenerator_IsSessionTerminated(const OgaGenerator* generator) {
  return generator->IsSessionTerminated();
}

OgaResult* OGA_API_CALL OgaGenerator_SetModelInput(OgaGenerator* generator, const char* name, OgaTensor* tensor) {
  OGA_TRY
  generator->extra_inputs_.push_back({std::string{name}, tensor->shared_from_this()});
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_SetInputs(OgaGenerator* generator, const OgaNamedTensors* p_named_tensors) {
  OGA_TRY
  generator->SetInputs(*p_named_tensors);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_AppendTokenSequences(OgaGenerator* generator, const OgaSequences* sequences) {
  OGA_TRY
  if (!generator) {
    throw std::runtime_error("generator is null");
  }
  if (!sequences || sequences->empty()) {
    throw std::runtime_error("input sequences are empty");
  } else if (sequences->size() != static_cast<size_t>(generator->state_->params_->search.batch_size)) {
    throw std::runtime_error("input sequences count does not match batch size");
  }
  std::vector<std::span<const int32_t>> span_sequences;
  span_sequences.reserve(sequences->size());
  for (size_t i = 0; i < sequences->size(); i++) {
    span_sequences.emplace_back((*sequences)[i]);
  }

  generator->AppendTokenSequences(span_sequences);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_AppendTokenSequencesWithLengths(
    OgaGenerator* generator, const OgaSequences* sequences,
    const size_t* valid_lengths, size_t valid_lengths_count) {
  OGA_TRY
  if (!generator) {
    throw std::runtime_error("generator is null");
  }
  if (!sequences || sequences->empty()) {
    throw std::runtime_error("input sequences are empty");
  }
  if (valid_lengths_count != 0 && !valid_lengths) {
    throw std::runtime_error("valid_lengths is null");
  }
  std::vector<std::span<const int32_t>> span_sequences;
  span_sequences.reserve(sequences->size());
  for (size_t i = 0; i < sequences->size(); i++) {
    span_sequences.emplace_back((*sequences)[i]);
  }

  generator->AppendTokenSequences(
      span_sequences, std::span<const size_t>{valid_lengths, valid_lengths_count});
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_AppendTokens(OgaGenerator* generator, const int32_t* input_ids, size_t input_ids_count) {
  OGA_TRY
  generator->AppendTokens(Generators::cpu_span<const int32_t>(input_ids, input_ids_count));
  return nullptr;
  OGA_CATCH
}

size_t OGA_API_CALL OgaGenerator_TokenCount(const OgaGenerator* generator) {
  return generator->TokenCount();
}

OgaResult* OGA_API_CALL OgaGenerator_GenerateNextToken(OgaGenerator* generator) {
  OGA_TRY
  generator->GenerateNextToken();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_GetNextTokens(const OgaGenerator* generator, const int32_t** out, size_t* out_count) {
  OGA_TRY
  // Transducer models (RNNT, TDT) bypass the standard search; return tokens
  // emitted by the most recent StepToken() call.
  if (auto* transducer = dynamic_cast<Generators::TransducerState*>(generator->state_.get())) {
    auto tokens = transducer->GetStepTokens();
    *out = tokens.data();
    *out_count = tokens.size();
    return nullptr;
  }
  auto tokens = generator->search_->GetNextTokens().CopyDeviceToCpu();
  *out = tokens.data();
  *out_count = tokens.size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_RewindTo(OgaGenerator* generator, size_t new_length) {
  OGA_TRY
  generator->RewindToLength(new_length);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_SnapshotState(OgaGenerator* generator) {
  OGA_TRY
  generator->SnapshotState();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_SetHiddenStates(OgaGenerator* generator, OgaTensor* hidden_states) {
  OGA_TRY
  generator->SetHiddenStates(hidden_states->shared_from_this());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_SetRuntimeOption(OgaGenerator* generator, const char* key, const char* value) {
  OGA_TRY
  generator->SetRuntimeOption(key, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_GetInput(const OgaGenerator* generator, const char* name, OgaTensor** out) {
  return OgaGenerator_GetInputOutput(generator, name, true, out);
}

OgaResult* OGA_API_CALL OgaGenerator_GetOutput(const OgaGenerator* generator, const char* name, OgaTensor** out) {
  return OgaGenerator_GetInputOutput(generator, name, false, out);
}

OgaResult* OGA_API_CALL OgaGenerator_GetLogits(OgaGenerator* generator, OgaTensor** out) {
  OGA_TRY
  auto logits_span = generator->GetLogits();
  const std::array<int64_t, 3> shape{generator->state_->params_->BatchBeamSize(), 1, generator->model_->config_->model.vocab_size};
  std::span<const float> cpu_logits_span = logits_span.CopyDeviceToCpu();
  const size_t expected_size = static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[2]);
  if (cpu_logits_span.size() != expected_size)
    throw std::runtime_error("Generator logits have " + std::to_string(cpu_logits_span.size()) +
                             " elements but the public logits shape requires " +
                             std::to_string(expected_size) + ".");

  // Copy logits to cpu tensor
  std::unique_ptr<OrtValue> ortvalue_clone = OrtValue::CreateTensor<float>(generator->model_->allocator_cpu_, shape);
  auto clone_span = std::span<float>(ortvalue_clone->GetTensorMutableData<float>(), cpu_logits_span.size());
  Generators::copy(cpu_logits_span, clone_span);
  auto tensor = std::make_shared<Generators::Tensor>(std::move(ortvalue_clone));
  *out = ReturnShared<OgaTensor>(tensor);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaGenerator_SetLogits(OgaGenerator* generator, OgaTensor* tensor) {
  OGA_TRY
  generator->PrepareForSetLogits();
  auto logits = generator->search_->GetLogits();
  if (!generator->computed_logits_ && logits.size() != 0) {
    throw std::runtime_error("logits are not computed yet. Please call GenerateNextToken or AppendTokens before calling SetLogits.");
  }
  size_t element_count = tensor->GetElementCount();
  auto new_logits_span = std::span<const float>(tensor->GetData<float>(), element_count);
  if (logits.size() == 0) {
    logits = generator->model_->p_device_inputs_->Allocate<float>(element_count);
    generator->SetLogits(logits);
  } else if (new_logits_span.size() != logits.size()) {
    throw std::runtime_error("Generator::SetLogits passed an array of size " +
                             std::to_string(new_logits_span.size()) + " but should be size " + std::to_string(logits.size()));
  }
  Generators::copy(new_logits_span, logits.CpuSpan());
  logits.CopyCpuToDevice();
  generator->computed_logits_ = true;
  return nullptr;
  OGA_CATCH
}

size_t OGA_API_CALL OgaGenerator_GetSequenceCount(const OgaGenerator* generator, size_t index) {
  // Transducer models (RNNT, TDT) bypass the standard search; the orchestrator
  // state owns the accumulated transcript directly.
  if (auto* transducer = dynamic_cast<Generators::TransducerState*>(generator->state_.get())) {
    return transducer->GetAllTokens().size();
  }
  return generator->GetSequence(static_cast<int>(index)).size();
}

const int32_t* OGA_API_CALL OgaGenerator_GetSequenceData(const OgaGenerator* generator, size_t index) {
  if (auto* transducer = dynamic_cast<Generators::TransducerState*>(generator->state_.get())) {
    return transducer->GetAllTokens().data();
  }
  return generator->GetSequence(static_cast<int>(index)).CopyDeviceToCpu().data();
}

OgaResult* OGA_API_CALL OgaGenerator_GetSpeculativeStats(const OgaGenerator* generator, OgaSpeculativeStats** out) {
  OGA_TRY
  if (!out)
    throw std::invalid_argument("out must not be null.");
  *out = ReturnUnique<OgaSpeculativeStats>(
      std::make_unique<Generators::SpeculativeStats>(generator->GetSpeculativeStats()));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroySpeculativeStats(OgaSpeculativeStats* stats) {
  delete static_cast<Generators::SpeculativeStats*>(stats);
}

OgaResult* OGA_API_CALL OgaSpeculativeStatsGetCount(
    const OgaSpeculativeStats* stats, const char* name, uint64_t* value) {
  OGA_TRY
  if (!stats || !name || !value)
    throw std::invalid_argument("stats, name, and value must not be null.");

  const std::string_view key{name};
  if (key == "rounds")
    *value = stats->rounds;
  else if (key == "completed_rounds")
    *value = stats->completed_rounds;
  else if (key == "interrupted_rounds")
    *value = stats->interrupted_rounds;
  else if (key == "active_rounds")
    *value = stats->active_rounds;
  else if (key == "draft_tokens_proposed")
    *value = stats->draft_tokens_proposed;
  else if (key == "draft_tokens_evaluated")
    *value = stats->draft_tokens_evaluated;
  else if (key == "draft_tokens_accepted")
    *value = stats->draft_tokens_accepted;
  else if (key == "correction_tokens")
    *value = stats->correction_tokens;
  else if (key == "bonus_tokens")
    *value = stats->bonus_tokens;
  else if (key == "tokens_queued")
    *value = stats->tokens_queued;
  else if (key == "tokens_emitted")
    *value = stats->tokens_emitted;
  else if (key == "tokens_discarded")
    *value = stats->tokens_discarded;
  else if (key == "tokens_buffered")
    *value = stats->tokens_buffered;
  else if (key == "draft_forward_passes")
    *value = stats->draft_forward_passes;
  else if (key == "target_forward_passes")
    *value = stats->target_forward_passes;
  else if (key == "effective_k")
    *value = stats->effective_k;
  else if (key == "adaptive_k_increases")
    *value = stats->adaptive_k_increases;
  else if (key == "adaptive_k_decreases")
    *value = stats->adaptive_k_decreases;
  else if (key == "adaptive_k_observations")
    *value = stats->adaptive_k_observations;
  else if (key == "adaptive_k_probes")
    *value = stats->adaptive_k_probes;
  else if (key == "cooldown_entries")
    *value = stats->cooldown_entries;
  else if (key == "cooldown_steps")
    *value = stats->cooldown_steps;
  else if (key == "cooldown_remaining")
    *value = stats->cooldown_remaining;
  else if (key == "standard_fallback_steps")
    *value = stats->standard_fallback_steps;
  else if (key == "mtp_failures")
    *value = stats->mtp_failures;
  else if (key == "dflash2_failures")
    *value = stats->dflash2_failures;
  else if (key == "dflash2_disables")
    *value = stats->dflash2_disables;
  else if (key == "dflash2_admission_misses")
    *value = stats->dflash2_admission_misses;
  else if (key == "dflash2_adaptive_width_2")
    *value = stats->dflash2_adaptive_width_2;
  else if (key == "dflash2_adaptive_width_3")
    *value = stats->dflash2_adaptive_width_3;
  else if (key == "dflash2_adaptive_width_4")
    *value = stats->dflash2_adaptive_width_4;
  else if (key == "dflash2_adaptive_width_7")
    *value = stats->dflash2_adaptive_width_7;
  else if (key == "dflash2_adaptive_width_15")
    *value = stats->dflash2_adaptive_width_15;
  else if (key == "full_accept_rounds")
    *value = stats->full_accept_rounds;
  else if (key == "partial_accept_rounds")
    *value = stats->partial_accept_rounds;
  else if (key == "zero_accept_rounds")
    *value = stats->zero_accept_rounds;
  else if (key == "target_verify_forward_passes")
    *value = stats->target_verify_forward_passes;
  else if (key == "target_reanchor_forward_passes")
    *value = stats->target_reanchor_forward_passes;
  else if (key == "target_reconciliation_forward_passes")
    *value = stats->target_reconciliation_forward_passes;
  else if (key == "ngram_lookup_hits")
    *value = stats->ngram_lookup_hits;
  else if (key == "ngram_lookup_misses")
    *value = stats->ngram_lookup_misses;
  else if (key == "ngram_lookup_tokens_proposed")
    *value = stats->ngram_lookup_tokens_proposed;
  else if (key == "ngram_chained_tokens_proposed")
    *value = stats->ngram_chained_tokens_proposed;
  else if (key == "ngram_grammar_candidate_rejections")
    *value = stats->ngram_grammar_candidate_rejections;
  else if (key == "ngram_history_syncs")
    *value = stats->ngram_history_syncs;
  else if (key == "ngram_history_tokens_synced")
    *value = stats->ngram_history_tokens_synced;
  else
    throw std::runtime_error(std::string(name) + " is an invalid name for OgaSpeculativeStatsGetCount.");
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSpeculativeStatsGetAcceptanceLengthCount(
    const OgaSpeculativeStats* stats, size_t accepted_length, uint64_t* value) {
  OGA_TRY
  if (!stats || !value)
    throw std::invalid_argument("stats and value must not be null.");
  if (accepted_length >= stats->acceptance_length_histogram.size())
    throw std::out_of_range("accepted_length is outside the statistics histogram.");
  *value = stats->acceptance_length_histogram[accepted_length];
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSpeculativeStatsGetAcceptanceLengthHistogramSize(
    const OgaSpeculativeStats* stats, size_t* value) {
  OGA_TRY
  if (!stats || !value)
    throw std::invalid_argument("stats and value must not be null.");
  *value = stats->acceptance_length_histogram.size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSpeculativeStatsGetNumber(
    const OgaSpeculativeStats* stats, const char* name, double* value) {
  OGA_TRY
  if (!stats || !name || !value)
    throw std::invalid_argument("stats, name, and value must not be null.");

  const std::string_view key{name};
  if (key == "total_draft_ms")
    *value = stats->total_draft_ms;
  else if (key == "total_target_ms")
    *value = stats->total_target_ms;
  else if (key == "total_reconciliation_ms")
    *value = stats->total_reconciliation_ms;
  else if (key == "total_target_verify_ms")
    *value = stats->total_target_verify_ms;
  else if (key == "total_target_reanchor_ms")
    *value = stats->total_target_reanchor_ms;
  else if (key == "total_ngram_history_sync_ms")
    *value = stats->total_ngram_history_sync_ms;
  else if (key == "total_ngram_lookup_ms")
    *value = stats->total_ngram_lookup_ms;
  else if (key == "avg_draft_ms_per_token")
    *value = stats->avg_draft_ms_per_token;
  else if (key == "acceptance_rate")
    *value = stats->acceptance_rate;
  else if (key == "avg_draft_tokens_per_round")
    *value = stats->avg_draft_tokens_per_round;
  else if (key == "mean_emitted_tokens_per_round")
    *value = stats->mean_emitted_tokens_per_round;
  else if (key == "expected_tokens_per_round")
    *value = stats->expected_tokens_per_round;
  else if (key == "avg_target_ms_per_round")
    *value = stats->avg_target_ms_per_round;
  else if (key == "target_baseline_ms_per_token")
    *value = stats->target_baseline_ms_per_token;
  else if (key == "target_overhead_ratio")
    *value = stats->target_overhead_ratio;
  else if (key == "estimated_speedup")
    *value = stats->estimated_speedup;
  else if (key == "observed_speedup")
    *value = stats->observed_speedup;
  else if (key == "adaptive_k_throughput")
    *value = stats->adaptive_k_throughput;
  else
    throw std::runtime_error(std::string(name) + " is an invalid name for OgaSpeculativeStatsGetNumber.");
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaSpeculativeStatsGetBool(
    const OgaSpeculativeStats* stats, const char* name, bool* value) {
  OGA_TRY
  if (!stats || !name || !value)
    throw std::invalid_argument("stats, name, and value must not be null.");

  if (std::string_view{name} == "formula_supported")
    *value = stats->formula_supported != 0;
  else
    throw std::runtime_error(std::string(name) + " is an invalid name for OgaSpeculativeStatsGetBool.");
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateTokenizer(const OgaModel* model, OgaTokenizer** out) {
  OGA_TRY
  auto tokenizer = model->CreateTokenizer();
  *out = ReturnShared<OgaTokenizer>(tokenizer);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateTokenizerFromConfig(const OgaConfig* config, OgaTokenizer** out) {
  OGA_TRY
  if (!config || !out)
    throw std::invalid_argument("config and out must not be null.");
  auto tokenizer = std::make_shared<Generators::Tokenizer>(*config);
  *out = ReturnShared<OgaTokenizer>(tokenizer);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateTokenizerFromPath(const char* model_path, OgaTokenizer** out) {
  OGA_TRY
  if (!model_path || !out)
    throw std::invalid_argument("model_path and out must not be null.");
  auto config = Generators::CreateConfig(Generators::GetOrtEnv(), model_path);
  auto tokenizer = std::make_shared<Generators::Tokenizer>(*config);
  *out = ReturnShared<OgaTokenizer>(tokenizer);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaUpdateTokenizerOptions(
    OgaTokenizer* tokenizer,
    const char* const* keys,
    const char* const* values,
    size_t num_options) {
  OGA_TRY

  if (!tokenizer)
    throw std::runtime_error("Tokenizer pointer is null");

  tokenizer->UpdateOptions(keys, values, num_options);

  return nullptr;

  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetBosTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetBosTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetEosTokenIds(const OgaTokenizer* tokenizer, const int32_t** eos_token_ids, size_t* token_count) {
  OGA_TRY
  auto& eos_ids = tokenizer->GetEosTokenIds();
  *eos_token_ids = eos_ids.data();
  *token_count = eos_ids.size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetPadTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetPadTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetBotTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetBotTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetEotTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetEotTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetBorTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetBorTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerGetEorTokenId(const OgaTokenizer* tokenizer, int32_t* out) {
  OGA_TRY
  *out = tokenizer->GetEorTokenId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerEncode(const OgaTokenizer* tokenizer, const char* str, OgaSequences* sequences) {
  OGA_TRY
  if (!tokenizer || !str || !sequences)
    throw std::invalid_argument("tokenizer, text, and sequences must not be null.");
  sequences->emplace_back(tokenizer->Encode(str));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerEncodeBatch(const OgaTokenizer* tokenizer, const char** strings, size_t count, OgaTensor** out) {
  OGA_TRY
  if (count > 0 && strings == nullptr)
    throw std::runtime_error("EncodeBatch: strings pointer must not be null when count > 0");
  auto tensor = tokenizer->EncodeBatch(std::span<const char*>(strings, count));
  *out = ReturnShared<OgaTensor>(tensor);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerToTokenId(const OgaTokenizer* tokenizer, const char* str, int32_t* token_id) {
  OGA_TRY
  *token_id = tokenizer->TokenToTokenId(str);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerDecode(const OgaTokenizer* tokenizer, const int32_t* tokens, size_t token_count, const char** out_string) {
  OGA_TRY
  *out_string = AllocOgaString(tokenizer->Decode({tokens, token_count}));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerApplyChatTemplate(const OgaTokenizer* tokenizer, const char* template_str, const char* messages, const char* tools, bool add_generation_prompt, const char** out_string) {
  OGA_TRY
  *out_string = AllocOgaString(tokenizer->ApplyChatTemplate(template_str, messages, tools, add_generation_prompt));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerDecodeBatch(const OgaTokenizer* tokenizer, const OgaTensor* tensor, OgaStringArray** out) {
  OGA_TRY
  auto shape = tensor->GetShape();
  if (shape.size() != 2)
    throw std::runtime_error("Expected a 2D tensor");
  auto strings = tokenizer->DecodeBatch(std::span<const int32_t>{tensor->GetData<int32_t>(), tensor->GetElementCount()}, shape[0]);
  *out = ReturnUnique<OgaStringArray>(std::make_unique<std::vector<std::string>>(std::move(strings)));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorDecode(const OgaMultiModalProcessor* processor, const int32_t* tokens, size_t token_count, const char** out_string) {
  OGA_TRY
  *out_string = AllocOgaString(processor->tokenizer_->Decode({tokens, token_count}));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateTokenizerStream(const OgaTokenizer* p, OgaTokenizerStream** out) {
  OGA_TRY
  *out = ReturnUnique<OgaTokenizerStream>(p->CreateStream());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateASRPostProcessor(const OgaGenerator* generator, OgaASRPostProcessor** out) {
  OGA_TRY
  if (!generator || !out) throw std::invalid_argument("Postprocessor arguments must not be null");
  *out = ReturnUnique<OgaASRPostProcessor>(std::make_unique<Generators::ASRPostProcessor>(*generator));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyPostProcessor(OgaPostProcessor* processor) {
  delete static_cast<Generators::PostProcessor*>(processor);
}

OgaPostProcessor* OGA_API_CALL OgaASRPostProcessorAsPostProcessor(OgaASRPostProcessor* processor) {
  return static_cast<OgaPostProcessor*>(static_cast<Generators::PostProcessor*>(processor));
}

OgaResult* OGA_API_CALL OgaPostProcessorProcessNext(OgaPostProcessor* processor) {
  OGA_TRY
  if (!processor) throw std::invalid_argument("Postprocessor must not be null");
  processor->ProcessNext();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaPostProcessorFinalize(OgaPostProcessor* processor) {
  OGA_TRY
  if (!processor) throw std::invalid_argument("Postprocessor must not be null");
  processor->Finalize();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaPostProcessorReset(OgaPostProcessor* processor) {
  OGA_TRY
  if (!processor) throw std::invalid_argument("Postprocessor must not be null");
  processor->Reset();
  return nullptr;
  OGA_CATCH
}

size_t OGA_API_CALL OgaASRPostProcessorGetResultCount(const OgaASRPostProcessor* processor) {
  return processor ? processor->GetNextResults().size() : 0;
}

const OgaASRPostProcessorResult* OGA_API_CALL OgaASRPostProcessorGetResult(const OgaASRPostProcessor* processor, size_t index) {
  if (!processor || index >= processor->GetNextResults().size()) return nullptr;
  return static_cast<const OgaASRPostProcessorResult*>(&processor->GetNextResults()[index]);
}

const char* OGA_API_CALL OgaASRPostProcessorResultGetText(const OgaASRPostProcessorResult* result) { return result ? result->text.c_str() : nullptr; }
const OgaASRPostProcessorTimestampResult* OGA_API_CALL OgaASRPostProcessorResultGetTimestampResult(const OgaASRPostProcessorResult* result) {
  if (!result || !result->timestamps) return nullptr;
  return static_cast<const OgaASRPostProcessorTimestampResult*>(&*result->timestamps);
}
size_t OGA_API_CALL OgaASRPostProcessorTimestampResultGetWordCount(const OgaASRPostProcessorTimestampResult* timestamps) { return timestamps ? timestamps->words.size() : 0; }
size_t OGA_API_CALL OgaASRPostProcessorTimestampResultGetSegmentCount(const OgaASRPostProcessorTimestampResult* timestamps) { return timestamps ? timestamps->segments.size() : 0; }
const OgaASRPostProcessorTimestampRecord* OGA_API_CALL OgaASRPostProcessorTimestampResultGetTimestampRecord(const OgaASRPostProcessorTimestampResult* timestamps, OgaTimestampRecordKind kind, size_t index) {
  if (!timestamps) return nullptr;
  switch (kind) {
    case OgaTimestampRecordKind_Words:
      return index < timestamps->words.size() ? static_cast<const OgaASRPostProcessorTimestampRecord*>(&timestamps->words[index]) : nullptr;
    case OgaTimestampRecordKind_Segments:
      return index < timestamps->segments.size() ? static_cast<const OgaASRPostProcessorTimestampRecord*>(&timestamps->segments[index]) : nullptr;
    default:
      return nullptr;
  }
}
const char* OGA_API_CALL OgaASRPostProcessorTimestampRecordGetText(const OgaASRPostProcessorTimestampRecord* record) { return record ? record->text.c_str() : nullptr; }
int64_t OGA_API_CALL OgaASRPostProcessorTimestampRecordGetStartFrame(const OgaASRPostProcessorTimestampRecord* record) { return record ? record->frame_interval.first : 0; }
int64_t OGA_API_CALL OgaASRPostProcessorTimestampRecordGetStopFrame(const OgaASRPostProcessorTimestampRecord* record) { return record ? record->frame_interval.second : 0; }
int64_t OGA_API_CALL OgaASRPostProcessorTimestampRecordGetStartTime(const OgaASRPostProcessorTimestampRecord* record) { return record ? record->time_interval.first : 0; }
int64_t OGA_API_CALL OgaASRPostProcessorTimestampRecordGetStopTime(const OgaASRPostProcessorTimestampRecord* record) { return record ? record->time_interval.second : 0; }

OgaResult* OGA_API_CALL OgaCreateTokenizerStreamFromProcessor(const OgaMultiModalProcessor* p, OgaTokenizerStream** out) {
  OGA_TRY
  *out = ReturnUnique<OgaTokenizerStream>(p->tokenizer_->CreateStream());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerStreamDecode(OgaTokenizerStream* p, int32_t token, const char** out) {
  OGA_TRY
  *out = p->Decode(token).c_str();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTokenizerStreamReset(OgaTokenizerStream* stream) {
  OGA_TRY
  stream->Reset();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateTensorFromBuffer(void* data, const int64_t* shape_dims, size_t shape_dims_count, OgaElementType element_type, OgaTensor** out) {
  OGA_TRY
  auto p_memory_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto ort_element_type = static_cast<ONNXTensorElementDataType>(element_type);
  size_t byte_count = Ort::SizeOf(ort_element_type);
  if (shape_dims_count > 0 && shape_dims == nullptr)
    throw std::runtime_error("shape_dims must not be null when shape_dims_count is non-zero");
  auto shape = std::span<const int64_t>{shape_dims, shape_dims_count};
  for (size_t i = 0; i < shape_dims_count; i++) {
    if (shape_dims[i] < 0)
      throw std::runtime_error("shape dimension must be non-negative");
    if (static_cast<uint64_t>(shape_dims[i]) > std::numeric_limits<size_t>::max())
      throw std::runtime_error("shape dimension exceeds size_t range");
    const size_t dim = static_cast<size_t>(shape_dims[i]);
    if (dim != 0 && byte_count > std::numeric_limits<size_t>::max() / dim)
      throw std::runtime_error("tensor byte count overflow");
    byte_count *= dim;
  }
  std::unique_ptr<OrtValue> ort_tensor;
  if (data)
    ort_tensor = OrtValue::CreateTensor(*p_memory_info, data, byte_count, shape, ort_element_type);
  else
    ort_tensor = OrtValue::CreateTensor(Ort::Allocator::GetWithDefaultOptions(), shape, ort_element_type);
  auto tensor = std::make_shared<Generators::Tensor>(std::move(ort_tensor));
  *out = ReturnShared<OgaTensor>(tensor);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTensorGetType(OgaTensor* tensor, OgaElementType* out) {
  OGA_TRY
  *out = static_cast<OgaElementType>(tensor->GetType());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTensorGetShapeRank(OgaTensor* tensor, size_t* out) {
  OGA_TRY
  *out = tensor->GetShape().size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTensorGetShape(OgaTensor* tensor, int64_t* shape_dims, size_t rank) {
  OGA_TRY
  auto shape = tensor->GetShape();
  if (rank != shape.size())
    throw std::runtime_error("shape_dims_count doesn't match result of OgaTensorGetShapeRank");
  std::copy(shape.begin(), shape.end(), shape_dims);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaTensorGetData(OgaTensor* tensor, void** out) {
  OGA_TRY
  *out = tensor->GetMutableRawData();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateNamedTensors(OgaNamedTensors** out) {
  OGA_TRY
  *out = ReturnUnique<OgaNamedTensors>(std::make_unique<Generators::NamedTensors>());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaNamedTensorsGet(OgaNamedTensors* named_tensors, const char* name, OgaTensor** out) {
  OGA_TRY
  auto iter = named_tensors->find(name);
  if (iter == named_tensors->end())
    *out = nullptr;
  else
    *out = ReturnShared<OgaTensor>(iter->second);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaNamedTensorsSet(OgaNamedTensors* named_tensors, const char* name, OgaTensor* tensor) {
  OGA_TRY(*named_tensors)
  [name] = tensor->shared_from_this();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaNamedTensorsDelete(OgaNamedTensors* named_tensors, const char* name) {
  OGA_TRY
  named_tensors->erase(name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaNamedTensorsCount(const OgaNamedTensors* named_tensors, size_t* out) {
  OGA_TRY
  *out = named_tensors->size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaNamedTensorsGetNames(const OgaNamedTensors* named_tensors, OgaStringArray** out) {
  OGA_TRY
  auto names = std::make_unique<std::vector<std::string>>();
  for (const auto& pair : *named_tensors)
    names->push_back(pair.first);
  *out = ReturnUnique<OgaStringArray>(std::move(names));
  return nullptr;
  OGA_CATCH
}

OGA_EXPORT OgaResult* OGA_API_CALL OgaSetCurrentGpuDeviceId(int device_id) {
  OGA_TRY
  Ort::SetCurrentGpuDeviceId(device_id);
  return nullptr;
  OGA_CATCH
}

OGA_EXPORT OgaResult* OGA_API_CALL OgaGetCurrentGpuDeviceId(int* device_id) {
  OGA_TRY
  *device_id = Ort::GetCurrentGpuDeviceId();
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateMultiModalProcessor(const OgaModel* model, OgaMultiModalProcessor** out) {
  OGA_TRY
  auto processor = model->CreateMultiModalProcessor();
  *out = ReturnShared<OgaMultiModalProcessor>(processor);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessImages(const OgaMultiModalProcessor* processor, const char* prompt, const OgaImages* images, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Image processor is not available for this model.");

  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompt, images, nullptr));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessImagesAndPrompts(const OgaMultiModalProcessor* processor, const OgaStringArray* prompts, const OgaImages* images, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Image processor is not available for this model.");

  std::vector<const char*> prompts_;
  for (const auto& prompt : *prompts)
    prompts_.push_back(prompt.c_str());
  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompts_, images, nullptr));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessAudios(const OgaMultiModalProcessor* processor, const char* prompt, const OgaAudios* audios, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Audio processor is not available for this model.");

  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompt, nullptr, audios));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessAudiosAndPrompts(const OgaMultiModalProcessor* processor, const OgaStringArray* prompts, const OgaAudios* audios, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Audio processor is not available for this model.");

  std::vector<const char*> prompts_;
  for (const auto& prompt : *prompts)
    prompts_.push_back(prompt.c_str());
  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompts_, nullptr, audios));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessImagesAndAudios(const OgaMultiModalProcessor* processor, const char* prompt, const OgaImages* images,
                                                           const OgaAudios* audios, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Processor is not available for this model.");

  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompt, images, audios));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaProcessorProcessImagesAndAudiosAndPrompts(const OgaMultiModalProcessor* processor, const OgaStringArray* prompts,
                                                                     const OgaImages* images, const OgaAudios* audios, OgaNamedTensors** input_tensors) {
  OGA_TRY
  if (!processor->processor_)
    throw std::runtime_error("Processor is not available for this model.");

  std::vector<const char*> prompts_;
  for (const auto& prompt : *prompts)
    prompts_.push_back(prompt.c_str());
  *input_tensors = ReturnUnique<OgaNamedTensors>(processor->Process(prompts_, images, audios));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateStringArray(OgaStringArray** out) {
  OGA_TRY
  *out = ReturnUnique<OgaStringArray>(std::make_unique<std::vector<std::string>>());
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaCreateStringArrayFromStrings(const char* const* strs, size_t count, OgaStringArray** out) {
  OGA_TRY
  auto string_array = std::make_unique<std::vector<std::string>>();
  for (size_t i = 0; i < count; i++)
    string_array->push_back(strs[i]);
  *out = ReturnUnique<OgaStringArray>(std::move(string_array));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaStringArrayAddString(OgaStringArray* string_array, const char* str) {
  OGA_TRY
  string_array->push_back(str);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaStringArrayGetCount(const OgaStringArray* string_array, size_t* out) {
  OGA_TRY
  *out = string_array->size();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaStringArrayGetString(const OgaStringArray* string_array, size_t index, const char** out) {
  OGA_TRY
  *out = string_array->at(index).c_str();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaCreateAdapters(const OgaModel* model, OgaAdapters** out) {
  OGA_TRY
  auto adapters = std::make_shared<Generators::Adapters>(model);
  *out = ReturnShared<OgaAdapters>(adapters);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaLoadAdapter(OgaAdapters* adapters, const char* adapter_file_path, const char* adapter_name) {
  OGA_TRY
  adapters->LoadAdapter(adapter_file_path, adapter_name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaUnloadAdapter(OgaAdapters* adapters, const char* adapter_name) {
  OGA_TRY
  adapters->UnloadAdapter(adapter_name);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaSetActiveAdapter(OgaGenerator* generator, OgaAdapters* adapters, const char* adapter_name) {
  OGA_TRY
  generator->state_->SetActiveAdapter(adapters, adapter_name);
  generator->LogAdapterActivated();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaCreateEngine(OgaModel* model, OgaEngine** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!model) {
    throw std::runtime_error("model must not be null.");
  }
  auto engine = std::make_shared<Generators::Engine>(model->shared_from_this());
  *out = ReturnShared<OgaEngine>(engine);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineGetCapabilities(
    const OgaEngine* engine, OgaEngineCapabilities** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  *out = ReturnUnique<OgaEngineCapabilities>(
      std::make_unique<Generators::EngineCapabilities>(engine->GetCapabilities()));
  return nullptr;
  OGA_CATCH
}

size_t OgaEngineCapabilitiesGetConfiguredMaxBatchSize(
    const OgaEngineCapabilities* capabilities) {
  return capabilities ? capabilities->configured_max_batch_size : 0;
}

size_t OgaEngineCapabilitiesGetMaxScheduledTokens(
    const OgaEngineCapabilities* capabilities) {
  return capabilities ? capabilities->max_scheduled_tokens : 0;
}

uint64_t OgaEngineCapabilitiesGetMaxRequestLength(
    const OgaEngineCapabilities* capabilities) {
  return capabilities ? capabilities->max_request_length : 0;
}

OgaResult* OgaCreateEngineEventBuffer(
    OgaEngine* engine,
    size_t capacity,
    OgaEngineEventBuffer** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  engine->ValidateOwnerThread();
  auto buffer = std::make_unique<Generators::EngineEventBuffer>(
      engine->shared_from_this(), engine, capacity);
  *out = ReturnUnique<OgaEngineEventBuffer>(std::move(buffer));
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineRun(
    OgaEngine* engine,
    OgaEngineEventBuffer* buffer) {
  OGA_TRY
  if (!buffer) {
    throw std::runtime_error("buffer must not be null.");
  }
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  if (buffer->engine_identity != engine) {
    throw std::runtime_error(
        "buffer must be used with the Engine that created it.");
  }
  auto bound_engine = buffer->bound_engine.lock();
  if (!bound_engine) {
    throw std::runtime_error(
        "Cannot use an Engine event Buffer after its Engine has been destroyed.");
  }
  bound_engine->ValidateRunAllowed();
  buffer->Invalidate();
  // Run publishes the count before it logs deferred warnings, so log callbacks can read the events.
  bound_engine->Run(buffer->events, &buffer->count);
  return nullptr;
  OGA_CATCH
}

size_t OgaEngineEventBufferGetCount(
    const OgaEngineEventBuffer* buffer) {
  return buffer ? buffer->count : 0;
}

const OgaEngineEvent* OgaEngineEventBufferGet(
    const OgaEngineEventBuffer* buffer,
    size_t index) {
  if (!buffer || index >= buffer->count) {
    return nullptr;
  }
  return static_cast<const OgaEngineEvent*>(&buffer->events[index]);
}

OgaResult* OgaEngineEventGetFlags(
    const OgaEngineEvent* event,
    OgaEngineEventFlags* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = OgaEngineEventFlag_None;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = event->flags;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetRequest(
    const OgaEngineEvent* event,
    const OgaRequest** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = event->request
             ? ReturnBorrowed<OgaRequest>(event->request)
             : nullptr;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetTurnId(
    const OgaEngineEvent* event,
    uint64_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = 0;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = event->turn_id;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetToken(
    const OgaEngineEvent* event,
    int32_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = 0;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = event->token;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetTerminalTokenId(
    const OgaEngineEvent* event,
    int32_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = -1;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  if ((event->flags & Generators::EngineEventFlagTurnFinished) &&
      event->finish_reason == Generators::GenerationFinishReason::EosToken) {
    *out = event->terminal_token_id;
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetFinishReason(
    const OgaEngineEvent* event,
    OgaFinishReason* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = OgaFinishReason_None;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = ToCFinishReason(event->finish_reason);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetMatchedStopStringIndex(
    const OgaEngineEvent* event,
    int32_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = -1;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = event->matched_stop_string_index;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetErrorCode(
    const OgaEngineEvent* event,
    OgaErrorCode* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = OgaErrorCode_None;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = static_cast<OgaErrorCode>(event->error_code);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineEventGetUsage(
    const OgaEngineEvent* event,
    const OgaTurnUsage** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!event) {
    throw std::runtime_error("event must not be null.");
  }
  *out = static_cast<const OgaTurnUsage*>(&event->usage);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnUsageGetPromptTokens(
    const OgaTurnUsage* usage,
    uint64_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = 0;
  if (!usage) {
    throw std::runtime_error("usage must not be null.");
  }
  *out = usage->prompt_tokens;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnUsageGetGeneratedTokens(
    const OgaTurnUsage* usage,
    uint64_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = 0;
  if (!usage) {
    throw std::runtime_error("usage must not be null.");
  }
  *out = usage->generated_tokens;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnUsageGetCachedPromptTokens(
    const OgaTurnUsage* usage,
    uint64_t* out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = 0;
  if (!usage) {
    throw std::runtime_error("usage must not be null.");
  }
  *out = usage->cached_prompt_tokens;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineHasPendingRequests(OgaEngine* engine, bool* out) {
  OGA_TRY
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = engine->HasPendingRequests();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineMaxDraftTokensPerProposal(const OgaEngine* engine, size_t* out) {
  OGA_TRY
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = engine->MaxDraftTokensPerStep();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineGetSpeculativeStats(
    const OgaEngine* engine, OgaSpeculativeStats** out) {
  OGA_TRY
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = ReturnUnique<OgaSpeculativeStats>(
      std::make_unique<Generators::SpeculativeStats>(engine->GetSpeculativeStats()));
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaEngineCreateRequest(
    OgaEngine* engine,
    const OgaRequestOptions* options,
    OgaRequest** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  if (!engine) {
    throw std::runtime_error("engine must not be null.");
  }
  auto request = engine->CreateRequest(
      options ? static_cast<const Generators::RequestOptions&>(*options)
              : Generators::RequestOptions{});
  *out = ReturnShared<OgaRequest>(request);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaCreateRequestOptions(OgaRequestOptions** out) {
  OGA_TRY
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  *out = ReturnUnique<OgaRequestOptions>(
      std::make_unique<Generators::RequestOptions>());
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestOptionsSetMaxSessionTokens(
    OgaRequestOptions* options, uint64_t max_session_tokens) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  if (max_session_tokens > std::numeric_limits<size_t>::max()) {
    throw std::overflow_error(
        "max_session_tokens (" + std::to_string(max_session_tokens) +
        ") exceeds the maximum internal size (" +
        std::to_string(std::numeric_limits<size_t>::max()) + ").");
  }
  if (max_session_tokens == 0) {
    options->max_session_tokens.reset();
  } else {
    options->max_session_tokens = static_cast<size_t>(max_session_tokens);
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestSetDraftTokens(OgaRequest* request, const OgaSequences* tokens) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  if (!tokens) {
    throw std::runtime_error("tokens must not be null.");
  }
  request->ValidateOwnerThread();
  if (tokens->size() > 1) {
    throw std::runtime_error("Request draft tokens must contain at most one sequence.");
  }
  request->SetDraftTokens(tokens->size() == 0 ? std::span<const int32_t>{} : (*tokens)[0]);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestCreateTurnOptions(
    OgaRequest* request, OgaTurnOptions** out) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  if (!out) {
    throw std::runtime_error("out must not be null.");
  }
  *out = nullptr;
  request->ValidateOwnerThread();
  if (Generators::IsClosed(request->Status())) {
    throw std::runtime_error("Cannot create Turn options for a closed Request.");
  }
  auto options = std::make_unique<Generators::TurnOptions>();
  options->request = request->shared_from_this();
  *out = ReturnUnique<OgaTurnOptions>(std::move(options));
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsSetMaxGeneratedTokens(
    OgaTurnOptions* options, uint64_t max_generated_tokens) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  options->ValidateOwnerThread();
  if (max_generated_tokens > std::numeric_limits<size_t>::max()) {
    throw std::overflow_error(
        "max_generated_tokens (" +
        std::to_string(max_generated_tokens) +
        ") exceeds the maximum internal size (" +
        std::to_string(std::numeric_limits<size_t>::max()) + ").");
  }
  if (max_generated_tokens == 0) {
    options->max_generated_tokens.reset();
  } else {
    options->max_generated_tokens =
        static_cast<size_t>(max_generated_tokens);
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsSetMinGeneratedTokens(
    OgaTurnOptions* options, uint64_t min_generated_tokens) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  options->ValidateOwnerThread();
  if (min_generated_tokens > std::numeric_limits<size_t>::max()) {
    throw std::overflow_error(
        "min_generated_tokens (" +
        std::to_string(min_generated_tokens) +
        ") exceeds the maximum internal size (" +
        std::to_string(std::numeric_limits<size_t>::max()) + ").");
  }
  if (min_generated_tokens == 0) {
    options->min_generated_tokens.reset();
  } else {
    options->min_generated_tokens =
        static_cast<size_t>(min_generated_tokens);
  }
  return nullptr;
  OGA_CATCH
}

// Every scalar setter below only records the caller's value. The complete resolved policy is
// validated at turn admission, before any Request mutation, so an inconsistent combination is
// rejected as a whole rather than one setter at a time.
#define OGA_TURN_SCALAR_SETTER(name, type, field)            \
  OgaResult* name(OgaTurnOptions* options, type value) {     \
    OGA_TRY                                                  \
    if (!options) {                                          \
      throw std::runtime_error("options must not be null."); \
    }                                                        \
    options->ValidateOwnerThread();                          \
    options->field = value;                                  \
    return nullptr;                                          \
    OGA_CATCH                                                \
  }

OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetDoSample, bool, do_sample)
OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetTemperature, float, temperature)
OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetTopP, float, top_p)
OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetTopK, int32_t, top_k)
OGA_TURN_SCALAR_SETTER(
    OgaTurnOptionsSetRepetitionPenalty, float, repetition_penalty)
OGA_TURN_SCALAR_SETTER(
    OgaTurnOptionsSetNoRepeatNgramSize, int32_t, no_repeat_ngram_size)
OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetSeed, uint64_t, seed)
OGA_TURN_SCALAR_SETTER(OgaTurnOptionsSetGuidanceFastForward, bool, guidance_fast_forward)

#undef OGA_TURN_SCALAR_SETTER

OgaResult* OgaTurnOptionsClearSeed(OgaTurnOptions* options) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  options->ValidateOwnerThread();
  options->seed.reset();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsSetGuidance(
    OgaTurnOptions* options, const char* guidance_type,
    const char* guidance_data) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  if (!guidance_type || !guidance_data) {
    throw std::runtime_error(
        "guidance_type and guidance_data must not be null.");
  }
  options->ValidateOwnerThread();
  // Validate before assignment so a malformed or unsupported request leaves the prior
  // configuration intact. The grammar itself is compiled at turn admission.
  if (!Generators::ValidateGuidanceRequest(guidance_type, guidance_data)) {
    throw std::runtime_error(
        "guidance_type and guidance_data must both be non-empty. Use "
        "OgaTurnOptionsClearGuidance for an unguided turn.");
  }
  if (options->delimited_guidance) {
    throw std::runtime_error(
        "Whole-turn guidance conflicts with delimited guidance. Use "
        "OgaTurnOptionsClearGuidance before changing guidance modes.");
  }
  options->guidance_type = guidance_type;
  options->guidance_data = guidance_data;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsSetDelimitedGuidance(
    OgaTurnOptions* options, int32_t opening_token,
    int32_t closing_token, const char* grammar) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  if (!grammar) {
    throw std::runtime_error("grammar must not be null.");
  }
  options->ValidateOwnerThread();
  if (opening_token < 0 || closing_token < 0 || opening_token == closing_token) {
    throw std::runtime_error(
        "opening_token and closing_token must be distinct nonnegative token IDs.");
  }
  if (!Generators::ValidateGuidanceRequest("lark_grammar", grammar)) {
    throw std::runtime_error("grammar must not be empty.");
  }
  if (!options->guidance_type.empty() || !options->guidance_data.empty()) {
    throw std::runtime_error(
        "Delimited guidance conflicts with whole-turn guidance. Use "
        "OgaTurnOptionsClearGuidance before changing guidance modes.");
  }

  // Allocate before replacing the old value so an invalid or failed update is atomic.
  std::optional<Generators::TurnOptions::DelimitedGuidance> next{
      Generators::TurnOptions::DelimitedGuidance{
          opening_token, closing_token, grammar}};
  options->delimited_guidance.swap(next);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsClearGuidance(OgaTurnOptions* options) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  options->ValidateOwnerThread();
  options->guidance_type.clear();
  options->guidance_data.clear();
  options->delimited_guidance.reset();
  options->guidance_fast_forward = false;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsReset(OgaTurnOptions* options) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  options->ValidateOwnerThread();
  options->Reset();
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaTurnOptionsSetStopStrings(
    OgaTurnOptions* options, const OgaStringArray* stop_strings) {
  OGA_TRY
  if (!options) {
    throw std::runtime_error("options must not be null.");
  }
  if (!stop_strings) {
    throw std::runtime_error("stop_strings must not be null.");
  }
  options->ValidateOwnerThread();
  // Validate before assignment so an invalid update leaves the prior configuration intact.
  Generators::ValidateStopStrings(std::span<const std::string>{*stop_strings});
  options->stop_strings = *stop_strings;
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestBeginTurn(
    OgaRequest* request,
    const OgaTurnOptions* turn_options,
    const int32_t* input_ids,
    uint64_t input_ids_count,
    uint64_t* out_turn_id) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  if (!out_turn_id) {
    throw std::runtime_error("out_turn_id must not be null.");
  }
  *out_turn_id = 0;
  request->ValidateOwnerThread();
  Generators::TurnOptions options;
  if (turn_options) {
    const auto bound_request = turn_options->request.lock();
    if (!bound_request || bound_request.get() != request) {
      throw std::runtime_error(
          "Turn options belong to a different or destroyed Request.");
    }
    // Snapshot the caller-owned options by value now, so reusing or mutating turn_options after
    // this call (or destroying it) cannot alter this already-active turn.
    options = *turn_options;
  }
  if (!input_ids && input_ids_count != 0) {
    throw std::runtime_error(
        "input_ids must not be null when input_ids_count is nonzero.");
  }
  if (input_ids_count > std::numeric_limits<size_t>::max()) {
    throw std::overflow_error(
        "input_ids_count (" + std::to_string(input_ids_count) +
        ") exceeds the maximum internal size (" +
        std::to_string(std::numeric_limits<size_t>::max()) + ").");
  }
  *out_turn_id = request->BeginTurn(
      std::span<const int32_t>{
          input_ids, static_cast<size_t>(input_ids_count)},
      options);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestBeginTurnWithImages(
    OgaRequest* request, const OgaTurnOptions* turn_options,
    const char* formatted_prompt, const OgaImages* images, uint64_t* out_turn_id) {
  OGA_TRY
  if (!request || !out_turn_id || !formatted_prompt)
    throw std::invalid_argument("request, formatted_prompt, and out_turn_id must not be null.");
  *out_turn_id = 0;
  request->ValidateOwnerThread();
  Generators::TurnOptions options;
  if (turn_options) {
    const auto owner = turn_options->request.lock();
    if (!owner || owner.get() != request)
      throw std::invalid_argument("Turn options belong to a different or destroyed Request.");
    options = *turn_options;
  }
  *out_turn_id = request->BeginTurn(formatted_prompt, options, images);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestCancelTurn(
    OgaRequest* request, uint64_t turn_id, bool* out_cancelled) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  if (!out_cancelled) {
    throw std::runtime_error("out_cancelled must not be null.");
  }
  *out_cancelled = request->Cancel(turn_id);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestRewindToStartOfTurn(
    OgaRequest* request, uint64_t turn_id) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  request->RewindToStartOfTurn(turn_id);
  return nullptr;
  OGA_CATCH
}

OgaResult* OgaRequestClose(OgaRequest* request) {
  OGA_TRY
  if (!request) {
    throw std::runtime_error("request must not be null.");
  }
  request->Close();
  return nullptr;
  OGA_CATCH
}

// NOTE: Every `delete` below casts the Oga* handle back to the internal base type that was
// actually allocated by the matching OgaCreate*/ReturnUnique call. Deleting through the Oga*
// pointer directly would trigger a new-delete-type-mismatch (heap corruption) on ABIs where
// sizeof(OgaX) > sizeof(BaseX) — e.g. MSVC does not apply empty-base optimization to the
// `OgaAbstract` secondary base across multiple inheritance by default, so the C++17 sized-delete
// would hand a mismatched allocation size to the allocator.
void OGA_API_CALL OgaDestroyStringArray(OgaStringArray* string_array) { delete static_cast<std::vector<std::string>*>(string_array); }
void OGA_API_CALL OgaDestroyResult(OgaResult* p) { delete static_cast<Generators::Result*>(p); }
void OGA_API_CALL OgaDestroyString(const char* p) { delete[] p; }
void OGA_API_CALL OgaDestroySequences(OgaSequences* p) { delete static_cast<Generators::TokenSequences*>(p); }
void OGA_API_CALL OgaDestroyConfig(OgaConfig* p) { delete static_cast<Generators::Config*>(p); }
void OGA_API_CALL OgaDestroyModel(OgaModel* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyGeneratorParams(OgaGeneratorParams* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyGenerator(OgaGenerator* p) { delete static_cast<Generators::Generator*>(p); }
void OGA_API_CALL OgaDestroyTokenizer(OgaTokenizer* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyTokenizerStream(OgaTokenizerStream* p) { delete static_cast<Generators::TokenizerStream*>(p); }
void OGA_API_CALL OgaDestroyTensor(OgaTensor* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyMultiModalProcessor(OgaMultiModalProcessor* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyImages(OgaImages* p) { delete static_cast<Generators::Images*>(p); }
void OGA_API_CALL OgaDestroyAudios(OgaAudios* p) { delete static_cast<Generators::Audios*>(p); }
void OGA_API_CALL OgaDestroyNamedTensors(OgaNamedTensors* p) { delete static_cast<Generators::NamedTensors*>(p); }
void OGA_API_CALL OgaDestroyAdapters(OgaAdapters* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyRuntimeSettings(OgaRuntimeSettings* p) { delete static_cast<Generators::RuntimeSettings*>(p); }
void OGA_API_CALL OgaDestroyEngine(OgaEngine* p) { p->ExternalRelease(); }
void OGA_API_CALL OgaDestroyEngineCapabilities(OgaEngineCapabilities* p) {
  delete static_cast<Generators::EngineCapabilities*>(p);
}
void OGA_API_CALL OgaDestroyEngineEventBuffer(OgaEngineEventBuffer* p) {
  delete static_cast<Generators::EngineEventBuffer*>(p);
}
void OGA_API_CALL OgaDestroyRequest(OgaRequest* p) { p->ExternalRelease(); }

OgaResult* OGA_API_CALL OgaCreateDiffuser(const OgaModel* model, OgaDiffuser** out) {
  OGA_TRY
  if (!out)
    throw std::invalid_argument("A diffuser output pointer is required.");
  *out = nullptr;
  if (!model)
    throw std::invalid_argument("A model is required.");
  *out = ReturnUnique<OgaDiffuser>(std::make_unique<Generators::Diffusion::Diffuser>(*model));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyDiffuser(OgaDiffuser* diffuser) {
  delete static_cast<Generators::Diffusion::Diffuser*>(diffuser);
}

OgaResult* OGA_API_CALL OgaCreateImageGenerationOptions(const char* prompt, OgaImageGenerationOptions** out) {
  OGA_TRY
  if (!out)
    throw std::invalid_argument("An image generation options output pointer is required.");
  *out = nullptr;
  if (!prompt)
    throw std::invalid_argument("An image prompt is required.");
  auto options = std::make_unique<ImageGenerationOptions>();
  options->prompt = prompt;
  *out = ReturnUnique<OgaImageGenerationOptions>(std::move(options));
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyImageGenerationOptions(OgaImageGenerationOptions* options) {
  delete static_cast<ImageGenerationOptions*>(options);
}

OgaResult* OGA_API_CALL OgaImageGenerationOptionsSetNegativePrompt(
    OgaImageGenerationOptions* options, const char* negative_prompt) {
  OGA_TRY
  if (!options)
    throw std::invalid_argument("Image generation options are required.");
  options->negative_prompt = negative_prompt ? negative_prompt : "";
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaImageGenerationOptionsSetSize(
    OgaImageGenerationOptions* options, int32_t width, int32_t height) {
  OGA_TRY
  if (!options)
    throw std::invalid_argument("Image generation options are required.");
  options->width = width;
  options->height = height;
  return nullptr;
  OGA_CATCH
}

#define OGA_IMAGE_OPTION_SETTER(function, type, field)                               \
  OgaResult* OGA_API_CALL function(OgaImageGenerationOptions* options, type value) { \
    OGA_TRY                                                                          \
    if (!options)                                                                    \
      throw std::invalid_argument("Image generation options are required.");         \
    options->field = value;                                                          \
    return nullptr;                                                                  \
    OGA_CATCH                                                                        \
  }
OGA_IMAGE_OPTION_SETTER(OgaImageGenerationOptionsSetSteps, int32_t, steps)
OGA_IMAGE_OPTION_SETTER(OgaImageGenerationOptionsSetGuidanceScale, float, guidance_scale)
OGA_IMAGE_OPTION_SETTER(OgaImageGenerationOptionsSetSeed, uint64_t, seed)
OGA_IMAGE_OPTION_SETTER(OgaImageGenerationOptionsSetPreviewInterval, int32_t, preview_interval)
#undef OGA_IMAGE_OPTION_SETTER

OgaResult* OGA_API_CALL OgaImageGenerationOptionsSetReferenceImage(
    OgaImageGenerationOptions* options, const uint8_t* pixels, size_t byte_count,
    int32_t width, int32_t height, size_t row_stride) {
  OGA_TRY
  if (!options)
    throw std::invalid_argument("Image generation options are required.");
  if (!pixels) {
    options->reference_image.reset();
  } else {
    if (!byte_count)
      throw std::invalid_argument("A reference image requires RGB8 pixels.");
    options->reference_image = Generators::Diffusion::ImageInput{{pixels, byte_count}, width, height, row_stride};
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaDiffuserGenerate(
    OgaDiffuser* diffuser, const OgaImageGenerationOptions* options, OgaImageProgressCallback progress,
    OgaImageCancellationCallback is_cancelled, void* context, OgaImageStatus* status, OgaGeneratedImage** out) {
  OGA_TRY
  namespace diffusion = Generators::Diffusion;
  if (!out || !status)
    throw std::invalid_argument("Image and status output pointers are required.");
  *out = nullptr;
  *status = OgaImageStatus_Ok;
  if (!diffuser || !options)
    throw std::invalid_argument("A diffuser and image generation options are required.");
  if (options->preview_interval < 0 || (options->preview_interval != 0 && !progress))
    throw std::invalid_argument("A positive preview interval requires a progress callback.");
  uint64_t seed = options->seed.value_or(0);
  if (!options->seed) {
    std::random_device entropy;
    seed = (uint64_t{entropy()} << 32) | entropy();
  }
  diffusion::ImageRequest request{
      options->prompt, options->negative_prompt, options->width, options->height, options->steps,
      options->guidance_scale, seed, options->reference_image};
  diffusion::ImageCallbacks callbacks;
  callbacks.preview_interval = options->preview_interval;
  if (is_cancelled)
    callbacks.is_cancelled = [&] { return is_cancelled(context); };
  if (progress)
    callbacks.progress = [&](int completed, int total, diffusion::ImageResult* preview) {
      auto* owned = preview ? ReturnUnique<OgaGeneratedImage>(std::make_unique<diffusion::ImageResult>(
                                  std::move(*preview)))
                            : nullptr;
      return progress(context, completed, total, owned);
    };
  try {
    auto image = diffuser->Generate(request, callbacks);
    *out = ReturnUnique<OgaGeneratedImage>(std::make_unique<diffusion::ImageResult>(std::move(image)));
  } catch (const diffusion::Cancelled&) {
    *status = OgaImageStatus_Cancelled;
  } catch (const diffusion::Busy&) {
    *status = OgaImageStatus_Busy;
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaDiffuserCheck(OgaDiffuser* diffuser, const OgaGeneratedImage* image,
                                         OgaImageStatus* status, bool* flagged) {
  OGA_TRY
  if (!diffuser || !image || !status || !flagged)
    throw std::invalid_argument("A diffuser, image, status and flag output are required.");
  *status = OgaImageStatus_Ok;
  *flagged = false;
  try {
    const auto checked = diffuser->Check(*image);
    if (!checked)
      *status = OgaImageStatus_CheckerUnavailable;
    else
      *flagged = *checked;
  } catch (const Generators::Diffusion::Busy&) {
    *status = OgaImageStatus_Busy;
  }
  return nullptr;
  OGA_CATCH
}

const uint8_t* OGA_API_CALL OgaGeneratedImageGetPixels(const OgaGeneratedImage* image, size_t* byte_count) {
  if (byte_count)
    *byte_count = image ? image->rgb.size() : 0;
  return image ? image->rgb.data() : nullptr;
}

int32_t OGA_API_CALL OgaGeneratedImageGetWidth(const OgaGeneratedImage* image) { return image ? image->width : 0; }
int32_t OGA_API_CALL OgaGeneratedImageGetHeight(const OgaGeneratedImage* image) { return image ? image->height : 0; }
uint64_t OGA_API_CALL OgaGeneratedImageGetSeed(const OgaGeneratedImage* image) { return image ? image->seed : 0; }

void OGA_API_CALL OgaDestroyGeneratedImage(OgaGeneratedImage* image) {
  delete static_cast<Generators::Diffusion::ImageResult*>(image);
}

void OGA_API_CALL OgaDestroyRequestOptions(OgaRequestOptions* p) {
  delete static_cast<Generators::RequestOptions*>(p);
}
void OGA_API_CALL OgaDestroyTurnOptions(OgaTurnOptions* p) {
  delete static_cast<Generators::TurnOptions*>(p);
}

#if defined(_MSC_VER)
#pragma warning(push)
// C4297: this extern "C" entry point is assumed non-throwing under /EHc, but it intentionally
// throws to report a registration failure to the caller -- exactly as the ORT registration call it
// wraps already does (that throw is simply not visible to the compiler because it is in another
// translation unit). The exception propagates and is caught by callers normally.
#pragma warning(disable : 4297)
#endif
void OGA_API_CALL OgaRegisterExecutionProviderLibrary(const char* registration_name, const char* library_path) {
  // Pre-flight the provider library before registering it. A failed ORT registration (e.g. a
  // hardware EP whose native runtime cannot initialize because the GPU was removed or disabled) can
  // leave ONNX Runtime with a half-registered library that crashes at environment teardown. By
  // verifying the library and its native dependencies load first, a broken EP fails cleanly here
  // with a descriptive error instead of destabilizing the process (see CanLoadLibrary).
  if (!CanLoadLibrary(library_path))
    throw std::runtime_error("Failed to register execution provider library '" + std::string(registration_name) +
                             "'. " + DetermineLoadLibraryError(library_path) +
                             " The required hardware or driver may be unavailable (for example, a GPU that has been "
                             "removed or disabled).");

  Ort::RegisterExecutionProviderLibrary(&(Generators::GetOrtEnv()), registration_name, fs::path(library_path).c_str());
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

void OGA_API_CALL OgaUnregisterExecutionProviderLibrary(const char* registration_name) {
  // ONNX Runtime requires every session on a library to be gone before it is unregistered, so the provider that keeps
  // sessions on it first releases them (or throws, leaving the library registered, while they are still in use).
  Generators::UnregisterExecutionProviderLibrary(registration_name);
}

OgaResult* OGA_API_CALL OgaCreateStreamingProcessor(OgaModel* model, OgaStreamingProcessor** out) {
  OGA_TRY
  auto processor = Generators::CreateStreamingProcessor(*model);
  *out = ReturnUnique<OgaStreamingProcessor>(std::move(processor));
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaStreamingProcessorProcess(OgaStreamingProcessor* processor, const float* audio_data, size_t num_samples, OgaNamedTensors** out) {
  OGA_TRY
  auto result = processor->Process(audio_data, num_samples);
  if (result) {
    *out = ReturnUnique<OgaNamedTensors>(std::move(result));
  } else {
    *out = nullptr;
  }
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaStreamingProcessorFlush(OgaStreamingProcessor* processor, OgaNamedTensors** out) {
  OGA_TRY
  auto result = processor->Flush();
  if (result) {
    *out = ReturnUnique<OgaNamedTensors>(std::move(result));
  } else {
    *out = nullptr;
  }
  return nullptr;
  OGA_CATCH
}

void OGA_API_CALL OgaDestroyStreamingProcessor(OgaStreamingProcessor* p) { delete static_cast<Generators::StreamingProcessor*>(p); }

OgaResult* OGA_API_CALL OgaStreamingProcessorSetOption(OgaStreamingProcessor* processor, const char* key, const char* value) {
  OGA_TRY
  processor->SetOption(key, value);
  return nullptr;
  OGA_CATCH
}

OgaResult* OGA_API_CALL OgaStreamingProcessorGetOption(const OgaStreamingProcessor* processor, const char* key, const char** value) {
  OGA_TRY
  auto result = processor->GetOption(key);
  *value = AllocOgaString(result);
  return nullptr;
  OGA_CATCH
}

}  // extern "C"
