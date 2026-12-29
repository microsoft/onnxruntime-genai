// Copyright (C) [2026] Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License. See License.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "generator/generators.h"
#include "models/model.h"
#include "models/multi_modal.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/preprocessing/nemotron_omni_processor.h"
#include "models/preprocessing/processor.h"

// nemotron_h_omni on test/models/nemotron-omni, whose encoders are fixed linear maps (see
// test/python/create/create_dummy_nemotron_omni_models.py): every feature row can be computed from
// the pixels or audio frames that went in, so a row in the wrong place or from the wrong slice shows.

namespace Generators::test {
namespace {

constexpr char kModelPath[] = MODEL_PATH "nemotron-omni";
constexpr int64_t kBlock = 32;  // pixels per feature row along each side
constexpr int64_t kHidden = 4;
constexpr int32_t kImageToken = 3;
constexpr int32_t kImageStartToken = 4;
constexpr int32_t kImageEndToken = 5;
constexpr int32_t kAudioToken = 6;
constexpr int32_t kDigitOne = 8;
constexpr int32_t kDigitTwo = 9;

std::shared_ptr<Model> LoadModel(std::string_view overlay = {}) {
  return CreateModel(GetOrtEnv(), CreateConfig(GetOrtEnv(), kModelPath, nullptr, overlay));
}

template <typename T>
std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t>& shape, const std::vector<T>& values) {
  auto value = OrtValue::CreateTensor<T>(Ort::Allocator::GetWithDefaultOptions(), shape);
  std::copy(values.begin(), values.end(), value->template GetTensorMutableData<T>());
  return std::make_shared<Tensor>(std::move(value));
}

// Multiples of 1/8 that differ from one element to the next, so the block averages are exact and no
// two slices hold the same pixels.
std::vector<float> MakeValues(size_t count) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>((i * 37 + 11) % 101) / 8.0f - 6.0f;
  return values;
}

// The rows the fixture encoders return for [slices, channels, height, width] pixels: one per 32x32
// block, in row-major block order, slice after slice.
std::vector<float> ExpectedVisionRows(const float* pixels, int64_t slices, int64_t channels, int64_t height, int64_t width) {
  std::vector<float> rows;
  for (int64_t s = 0; s < slices; ++s) {
    for (int64_t block_y = 0; block_y < height / kBlock; ++block_y) {
      for (int64_t block_x = 0; block_x < width / kBlock; ++block_x) {
        std::array<double, 6> mean{};
        for (int64_t c = 0; c < channels; ++c) {
          for (int64_t y = block_y * kBlock; y < (block_y + 1) * kBlock; ++y) {
            for (int64_t x = block_x * kBlock; x < (block_x + 1) * kBlock; ++x) {
              mean[static_cast<size_t>(c)] += pixels[((s * channels + c) * height + y) * width + x];
            }
          }
          mean[static_cast<size_t>(c)] /= static_cast<double>(kBlock * kBlock);
        }
        // An image row is (r, g, b, r + g + b); a pair of video frames, here six channels, weighs
        // its second frame twice.
        const double weight = channels == 6 ? 2.0 : 0.0;
        double sum = 0.0;
        for (const double value : mean) sum += value;
        for (size_t c = 0; c < 3; ++c) rows.push_back(static_cast<float>(mean[c] + weight * mean[c + 3]));
        rows.push_back(static_cast<float>(sum));
      }
    }
  }
  return rows;
}

// The rows of the fixture speech encoder: a frame (a, b) becomes (a, b, a + b, a - b).
std::vector<float> ExpectedAudioRows(const std::vector<float>& frames) {
  std::vector<float> rows;
  for (size_t i = 0; i + 1 < frames.size(); i += 2) {
    rows.insert(rows.end(), {frames[i], frames[i + 1], frames[i] + frames[i + 1], frames[i] - frames[i + 1]});
  }
  return rows;
}

void ExpectRows(const float* actual, const std::vector<float>& expected) {
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_NEAR(actual[i], expected[i], 1e-4f) << "row " << i / kHidden << ", column " << i % kHidden;
  }
}

struct Pixels {
  std::vector<int64_t> shape;  // [slices, channels, height, width]
  std::vector<float> values;

  Pixels(int64_t slices, int64_t channels, int64_t height, int64_t width)
      : shape{slices, channels, height, width},
        values{MakeValues(static_cast<size_t>(slices * channels * height * width))} {}

  int64_t NumRows() const { return shape[0] * (shape[2] / kBlock) * (shape[3] / kBlock); }
  std::vector<float> Rows() const { return ExpectedVisionRows(values.data(), shape[0], shape[1], shape[2], shape[3]); }
  std::shared_ptr<Tensor> AsTensor() const { return MakeTensor(shape, values); }

  // The same tensor as the frames of a clip. The video encoder pairs consecutive frames, and
  // [2 * pairs, 3, H, W] holds its values in the order of [pairs, 6, H, W].
  int64_t NumVideoRows() const { return NumRows() / 2; }
  std::vector<float> VideoRows() const {
    return ExpectedVisionRows(values.data(), shape[0] / 2, 2 * shape[1], shape[2], shape[3]);
  }
};

struct TestVisionState : NemotronOmniVisionState {
  using NemotronOmniVisionState::NemotronOmniVisionState;
  using State::run_options_;

  bool bind_views = true;
  bool CanBindOffsetViews(const DeviceInterface& device) const override {
    return bind_views && NemotronOmniVisionState::CanBindOffsetViews(device);
  }
};

// Runs the vision state alone and returns the [num_image_tokens, hidden] rows it leaves for the
// embedding model.
std::vector<float> RunVision(const Model& model, const std::vector<ExtraInput>& inputs, int64_t num_image_tokens,
                             bool bind_views = true) {
  auto params = CreateGeneratorParams(model);
  TestVisionState state{dynamic_cast<const MultiModalLanguageModel&>(model), *params};
  state.bind_views = bind_views;
  state.SetExtraInputs(inputs, 1, num_image_tokens);
  DeviceSpan<int32_t> tokens;
  state.Run(0, tokens);

  OrtValue* features = state.GetOutput("image_features");
  const auto info = features->GetTensorTypeAndShapeInfo();
  EXPECT_EQ(info->GetShape(), (std::vector<int64_t>{num_image_tokens, kHidden}));
  const float* data = features->GetTensorData<float>();
  return {data, data + info->GetElementCount()};
}

std::vector<float> RunVision(const Model& model, const Pixels& pixels, bool bind_views = true) {
  return RunVision(model, {{"pixel_values", pixels.AsTensor()}}, pixels.NumRows(), bind_views);
}

std::vector<float> RunVideo(const Model& model, const Pixels& frames) {
  return RunVision(model, {{"pixel_values_videos", frames.AsTensor()}}, frames.NumVideoRows());
}

std::string VisionError(const Model& model, const std::vector<ExtraInput>& inputs, int64_t num_image_tokens) {
  try {
    RunVision(model, inputs, num_image_tokens);
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

// A prompt with `image_tokens` image placeholders and `audio_tokens` audio placeholders.
std::vector<int32_t> PromptIds(int64_t image_tokens, int64_t audio_tokens) {
  std::vector<int32_t> ids{kDigitOne};
  if (image_tokens > 0) {
    ids.push_back(kImageStartToken);
    ids.insert(ids.end(), static_cast<size_t>(image_tokens), kImageToken);
    ids.push_back(kImageEndToken);
  }
  ids.insert(ids.end(), static_cast<size_t>(audio_tokens), kAudioToken);
  ids.push_back(kDigitTwo);
  return ids;
}

void AddPrompt(NamedTensors& inputs, int64_t image_tokens, int64_t audio_tokens) {
  const auto ids = PromptIds(image_tokens, audio_tokens);
  inputs["input_ids"] = MakeTensor<int32_t>({1, static_cast<int64_t>(ids.size())}, ids);
}

void AddPixels(NamedTensors& inputs, const Pixels& pixels) {
  inputs["pixel_values"] = pixels.AsTensor();
  inputs["num_image_tokens"] = MakeTensor<int64_t>({1}, {pixels.NumRows()});
}

void AddFrames(NamedTensors& inputs, const Pixels& frames) {
  inputs["pixel_values_videos"] = frames.AsTensor();
  inputs["num_image_tokens"] = MakeTensor<int64_t>({1}, {frames.NumVideoRows()});
}

std::vector<float> AddAudio(NamedTensors& inputs, int64_t frames) {
  const auto values = MakeValues(static_cast<size_t>(frames * 2));
  inputs["audio_embeds"] = MakeTensor<float>({1, frames, 2}, values);
  inputs["audio_attention_mask"] = MakeTensor<int64_t>({1, frames}, std::vector<int64_t>(static_cast<size_t>(frames), 1));
  inputs["audio_sizes"] = MakeTensor<int64_t>({1}, {frames});
  return values;
}

// The embeddings the decoder was given at the positions of `token` in the prompt.
std::vector<float> EmbeddingsAt(Generator& generator, const std::vector<int32_t>& prompt, int32_t token) {
  OrtValue* embeds = generator.state_->GetOutput("inputs_embeds");
  EXPECT_EQ(embeds->GetTensorTypeAndShapeInfo()->GetShape(),
            (std::vector<int64_t>{1, static_cast<int64_t>(prompt.size()), kHidden}));
  const float* data = embeds->GetTensorData<float>();
  std::vector<float> rows;
  for (size_t i = 0; i < prompt.size(); ++i) {
    if (prompt[i] == token) rows.insert(rows.end(), data + i * kHidden, data + (i + 1) * kHidden);
  }
  return rows;
}

std::string SetInputsError(const Model& model, const NamedTensors& inputs) {
  auto params = CreateGeneratorParams(model);
  Generator generator{model, *params};
  try {
    generator.SetInputs(inputs);
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void ExpectContains(const std::string& message, std::string_view part) {
  EXPECT_NE(message.find(part), std::string::npos) << "got: " << message;
}

}  // namespace

// The published image encoder takes one image per run. Every slice's rows must land after the
// previous slice's, whether the slices are bound in place or copied.
TEST(NemotronOmniVisionStateTest, RunsABatchOneEncoderOncePerSliceInSliceOrder) {
  const auto model = LoadModel();
  const Pixels pixels{3, 3, 2 * kBlock, 3 * kBlock};
  for (const bool bind_views : {true, false}) {
    SCOPED_TRACE(bind_views ? "slices bound as views" : "slices copied");
    const auto rows = RunVision(*model, pixels, bind_views);
    ASSERT_EQ(rows.size(), static_cast<size_t>(3 * 6 * kHidden));
    ExpectRows(rows.data(), pixels.Rows());
  }
}

// The published video encoder takes the RGB frames of a clip under an input name of its own and
// pairs them itself. Its frames have the shape of images, [N, 3, H, W], so it is the name that
// sends them to the encoder of model.vision.video_filename, in one run.
TEST(NemotronOmniVisionStateTest, RunsPairedFramesOnTheVideoEncoderNamedByTheirInput) {
  const auto model = LoadModel();
  for (const int64_t num_frames : {2, 4, 6}) {
    SCOPED_TRACE("frames: " + std::to_string(num_frames));
    // A pair of 64x64 frames is 4 rows. Run as two images, it would be 8.
    const Pixels frames{num_frames, 3, 2 * kBlock, 2 * kBlock};
    const auto video_rows = RunVideo(*model, frames);
    ASSERT_EQ(video_rows.size(), static_cast<size_t>(num_frames / 2 * 4 * kHidden));
    ExpectRows(video_rows.data(), frames.VideoRows());

    // The same tensor under the image encoder's name is that many images.
    const auto image_rows = RunVision(*model, frames);
    ASSERT_EQ(image_rows.size(), static_cast<size_t>(num_frames * 4 * kHidden));
    ExpectRows(image_rows.data(), frames.Rows());
  }
}

// An export may instead ship a config overlay that swaps its video encoder in for model.vision
// and names the encoder's input there. The frames then run on the vision session.
TEST(NemotronOmniVisionStateTest, RunsFramesOnAVideoEncoderSwappedInForTheImageEncoder) {
  const auto model = LoadModel(R"({"model":{"vision":{
      "filename":"video.onnx","video_filename":"","inputs":{"pixel_values":"pixel_values_videos"}}}})");
  const Pixels frames{4, 3, 2 * kBlock, 2 * kBlock};
  const auto rows = RunVideo(*model, frames);
  ASSERT_EQ(rows.size(), static_cast<size_t>(2 * 4 * kHidden));
  ExpectRows(rows.data(), frames.VideoRows());
}

// An encoder may return [slices, rows, hidden] where the embedding model reads [rows, hidden].
TEST(NemotronOmniVisionStateTest, TakesTheOutputRankFromTheEncoder) {
  struct Case {
    const char* filename;
    int64_t slices;
  };
  for (const auto& test_case : {Case{"vision_rank3.onnx", 1}, Case{"vision_rank3.onnx", 3},
                                Case{"vision_batched.onnx", 3}, Case{"vision_batched_rank3.onnx", 3}}) {
    SCOPED_TRACE(std::string(test_case.filename) + ", slices: " + std::to_string(test_case.slices));
    const auto model =
        LoadModel(std::string(R"({"model":{"vision":{"filename":")") + test_case.filename + R"("}}})");
    const Pixels pixels{test_case.slices, 3, 2 * kBlock, 3 * kBlock};
    for (const bool bind_views : {true, false}) {
      const auto rows = RunVision(*model, pixels, bind_views);
      ASSERT_EQ(rows.size(), static_cast<size_t>(pixels.NumRows() * kHidden));
      ExpectRows(rows.data(), pixels.Rows());
    }
  }
}

// The video encoder of this package takes a feature_scale the image encoder does not have.
TEST(NemotronOmniVisionStateTest, BindsTheInputsOfTheEncoderTheRequestRuns) {
  const auto model = LoadModel(R"({"model":{"vision":{"video_filename":"video_scaled.onnx"}}})");
  const auto scale = MakeTensor<float>({1}, {3.0f});

  const Pixels frames{4, 3, 2 * kBlock, 2 * kBlock};
  auto expected = frames.VideoRows();
  for (float& value : expected) value *= 3.0f;
  const auto video_rows = RunVision(*model, {{"pixel_values_videos", frames.AsTensor()}, {"feature_scale", scale}},
                                    frames.NumVideoRows());
  ExpectRows(video_rows.data(), expected);

  ExpectContains(VisionError(*model, {{"pixel_values_videos", frames.AsTensor()}}, frames.NumVideoRows()),
                 "the video encoder takes an input \"feature_scale\" that the request does not supply");

  // The image encoder has no such input, with or without the tensor in the request.
  const Pixels image{1, 3, 2 * kBlock, 3 * kBlock};
  ExpectRows(RunVision(*model, image).data(), image.Rows());
  ExpectRows(RunVision(*model, {{"pixel_values", image.AsTensor()}, {"feature_scale", scale}}, image.NumRows()).data(),
             image.Rows());
}

// model.vision.inputs.pixel_values_videos names the frames, in the request and in the video graph.
TEST(NemotronOmniVisionStateTest, TakesTheNameOfTheVideoInputFromTheConfig) {
  const Pixels frames{4, 3, 2 * kBlock, 2 * kBlock};

  // The graph's input is still pixel_values_videos, which this config no longer calls the video input.
  const auto renamed = LoadModel(R"({"model":{"vision":{"inputs":{"pixel_values_videos":"frames"}}}})");
  const auto message = VisionError(*renamed, {{"frames", frames.AsTensor()}}, frames.NumVideoRows());
  ExpectContains(message, "model.vision.video_filename (video.onnx) has no input \"frames\"");

  // One name for both encoders leaves a request no way to pick one.
  std::string load_error;
  try {
    LoadModel(R"({"model":{"vision":{"inputs":{"pixel_values_videos":"pixel_values"}}}})");
  } catch (const std::exception& e) {
    load_error = e.what();
  }
  ExpectContains(load_error, "the image and the video encoder need different input names");
}

TEST(NemotronOmniVisionStateTest, RejectsAVideoEncoderWhoseFeaturesDifferFromTheImageEncoder) {
  const auto model = LoadModel(R"({"model":{"vision":{"video_filename":"video_wide.onnx"}}})");
  const Pixels frames{4, 3, 2 * kBlock, 2 * kBlock};
  const auto message = VisionError(*model, {{"pixel_values_videos", frames.AsTensor()}}, frames.NumVideoRows());
  ExpectContains(message, "video_wide.onnx");
  ExpectContains(message, "of width 5, but the image encoder returns float32 of width 4");
}

TEST(NemotronOmniVisionStateTest, RejectsPixelsNoEncoderTakes) {
  const auto model = LoadModel();
  const Pixels four_channels{1, 4, 2 * kBlock, 2 * kBlock};
  ExpectContains(VisionError(*model, {{"pixel_values", four_channels.AsTensor()}}, 4),
                 "pixel_values has 4 channels, but the image encoder takes 3");

  // Two frames stacked in the channels are not an input of either encoder.
  const Pixels stacked_frames{2, 6, 2 * kBlock, 2 * kBlock};
  ExpectContains(VisionError(*model, {{"pixel_values", stacked_frames.AsTensor()}}, stacked_frames.NumRows()),
                 "pixel_values has 6 channels, but the image encoder takes 3");
  ExpectContains(VisionError(*model, {{"pixel_values_videos", stacked_frames.AsTensor()}}, stacked_frames.NumRows()),
                 "pixel_values_videos has 6 channels, but the video encoder takes 3");

  const Pixels slices{3, 3, 2 * kBlock, 2 * kBlock};
  ExpectContains(VisionError(*model, {{"pixel_values", slices.AsTensor()}}, 10),
                 "10 image tokens cannot be split over 3 equally sized slices");

  // Images and a video in one request would both claim the rows of num_image_tokens.
  const Pixels frames{2, 3, 2 * kBlock, 2 * kBlock};
  ExpectContains(VisionError(*model, {{"pixel_values", slices.AsTensor()}, {"pixel_values_videos", frames.AsTensor()}},
                             frames.NumVideoRows()),
                 "the request carries both pixel_values and pixel_values_videos");

  const auto without_video = LoadModel(R"({"model":{"vision":{"video_filename":""}}})");
  ExpectContains(VisionError(*without_video, {{"pixel_values_videos", frames.AsTensor()}}, frames.NumVideoRows()),
                 "model.vision.video_filename is not set");
}

#if ORT_API_VERSION >= 23
// The encoders are bound to other buffers on every run, which a provider capturing the encoder
// session's graph would replay. The run opts out whether or not the decoder captures.
TEST(NemotronOmniVisionStateTest, OptsEveryEncoderRunOutOfGraphCapture) {
  const auto model = LoadModel();
  auto params = CreateGeneratorParams(*model);
  ASSERT_FALSE(params->use_graph_capture);
  const Pixels pixels{2, 3, 2 * kBlock, 2 * kBlock};
  for (const bool video : {false, true}) {
    SCOPED_TRACE(video ? "video encoder" : "image encoder");
    // The state keeps pointers to the names.
    const std::vector<ExtraInput> inputs{{video ? "pixel_values_videos" : "pixel_values", pixels.AsTensor()}};
    TestVisionState state{dynamic_cast<const MultiModalLanguageModel&>(*model), *params};
    state.SetExtraInputs(inputs, 1, video ? pixels.NumVideoRows() : pixels.NumRows());
    DeviceSpan<int32_t> tokens;
    state.Run(0, tokens);
    const char* graph_id = Ort::api->GetRunConfigEntry(state.run_options_.get(), "gpu_graph_id");
    ASSERT_NE(graph_id, nullptr);
    EXPECT_STREQ(graph_id, "-1");
  }

  struct TestSpeechState : NemotronOmniSpeechState {
    using NemotronOmniSpeechState::NemotronOmniSpeechState;
    using State::run_options_;
  };
  const std::vector<ExtraInput> audio{{"audio_embeds", MakeTensor<float>({1, 5, 2}, MakeValues(10))},
                                      {"audio_attention_mask", MakeTensor<int64_t>({1, 5}, {1, 1, 1, 1, 1})}};
  TestSpeechState speech{dynamic_cast<const MultiModalLanguageModel&>(*model), *params};
  speech.SetExtraInputs(audio, 5);
  DeviceSpan<int32_t> tokens;
  speech.Run(0, tokens);
  const char* graph_id = Ort::api->GetRunConfigEntry(speech.run_options_.get(), "gpu_graph_id");
  ASSERT_NE(graph_id, nullptr);
  EXPECT_STREQ(graph_id, "-1");
}
#endif

// The whole prompt stage: each encoder's rows reach the decoder at their placeholders, in order.
TEST(NemotronOmniPipelineTest, PutsImageAndAudioRowsAtTheirPlaceholders) {
  const auto model = LoadModel();
  const Pixels pixels{3, 3, 2 * kBlock, 3 * kBlock};
  NamedTensors inputs;
  AddPixels(inputs, pixels);
  const auto frames = AddAudio(inputs, 5);
  AddPrompt(inputs, pixels.NumRows(), 5);
  const auto prompt = PromptIds(pixels.NumRows(), 5);

  auto params = CreateGeneratorParams(*model);
  Generator generator{*model, *params};
  generator.SetInputs(inputs);

  const auto image_rows = EmbeddingsAt(generator, prompt, kImageToken);
  ASSERT_EQ(image_rows.size(), static_cast<size_t>(pixels.NumRows() * kHidden));
  ExpectRows(image_rows.data(), pixels.Rows());
  const auto audio_rows = EmbeddingsAt(generator, prompt, kAudioToken);
  ASSERT_EQ(audio_rows.size(), static_cast<size_t>(5 * kHidden));
  ExpectRows(audio_rows.data(), ExpectedAudioRows(frames));

  // Decoding goes on without the encoders.
  for (int step = 0; step < 3; ++step) generator.GenerateNextToken();
  EXPECT_EQ(generator.GetSequence(0).size(), prompt.size() + 3);
}

TEST(NemotronOmniPipelineTest, PutsVideoRowsAtTheirPlaceholders) {
  const auto model = LoadModel();
  const Pixels frames{8, 3, 2 * kBlock, 2 * kBlock};
  NamedTensors inputs;
  AddFrames(inputs, frames);
  AddPrompt(inputs, frames.NumVideoRows(), 0);
  const auto prompt = PromptIds(frames.NumVideoRows(), 0);

  auto params = CreateGeneratorParams(*model);
  Generator generator{*model, *params};
  generator.SetInputs(inputs);

  const auto rows = EmbeddingsAt(generator, prompt, kImageToken);
  ASSERT_EQ(rows.size(), static_cast<size_t>(frames.NumVideoRows() * kHidden));
  ExpectRows(rows.data(), frames.VideoRows());

  // Decoding goes on without the encoders.
  for (int step = 0; step < 3; ++step) generator.GenerateNextToken();
  EXPECT_EQ(generator.GetSequence(0).size(), prompt.size() + 3);
}

TEST(NemotronOmniPipelineTest, AnswersTextWithoutRunningAnEncoder) {
  const auto model = LoadModel();
  NamedTensors inputs;
  AddPrompt(inputs, 0, 0);
  auto params = CreateGeneratorParams(*model);
  Generator generator{*model, *params};
  generator.SetInputs(inputs);
  generator.GenerateNextToken();
  EXPECT_EQ(generator.GetSequence(0).size(), 3U);
}

// A count sizes the feature buffer and decides whether an encoder runs, so a request whose counts
// and tensors disagree is refused instead of being answered without its media.
TEST(NemotronOmniPipelineTest, RejectsCountsThatDoNotDescribeTheRequest) {
  const auto model = LoadModel();
  const Pixels pixels{1, 3, 2 * kBlock, 2 * kBlock};

  const auto with_image_count = [&](std::shared_ptr<Tensor> count) {
    NamedTensors inputs;
    AddPixels(inputs, pixels);
    AddPrompt(inputs, pixels.NumRows(), 0);
    inputs["num_image_tokens"] = std::move(count);
    return SetInputsError(*model, inputs);
  };
  ExpectContains(with_image_count(MakeTensor<float>({1}, {4.0f})), "num_image_tokens must be an int64 tensor, got float32");
  ExpectContains(with_image_count(MakeTensor<int32_t>({1}, {4})), "num_image_tokens must be an int64 tensor, got int32");
  ExpectContains(with_image_count(MakeTensor<int64_t>({2}, {8, -4})), "num_image_tokens holds -4");
  ExpectContains(with_image_count(MakeTensor<int64_t>({1}, {1025})), "counts more tokens than model.context_length (1024)");
  ExpectContains(with_image_count(MakeTensor<int64_t>({2}, {INT64_MAX, INT64_MAX})),
                 "counts more tokens than model.context_length (1024)");
  ExpectContains(with_image_count(MakeTensor<int64_t>({1}, {0})), "pixel_values was supplied without a positive num_image_tokens");

  // Described as device memory, which the host cannot read the counts from.
  std::array<int64_t, 1> device_storage{4};
  const auto device_memory = OrtMemoryInfo::Create("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  ExpectContains(with_image_count(std::make_shared<Tensor>(
                     OrtValue::CreateTensor<int64_t>(*device_memory, device_storage, std::array<int64_t, 1>{1}))),
                 "num_image_tokens must be in CPU memory");

  {
    NamedTensors inputs;
    AddPixels(inputs, pixels);
    AddPrompt(inputs, pixels.NumRows(), 0);
    inputs.erase("num_image_tokens");
    ExpectContains(SetInputsError(*model, inputs), "pixel_values was supplied without a positive num_image_tokens");
  }
  {
    NamedTensors inputs;
    AddPixels(inputs, pixels);
    AddPrompt(inputs, pixels.NumRows(), 0);
    inputs.erase("pixel_values");
    ExpectContains(SetInputsError(*model, inputs),
                   "num_image_tokens counts 4 tokens, but no pixel_values or pixel_values_videos was supplied");
  }
  {
    const Pixels frames{2, 3, 2 * kBlock, 2 * kBlock};
    NamedTensors inputs;
    AddFrames(inputs, frames);
    AddPrompt(inputs, frames.NumVideoRows(), 0);
    inputs.erase("num_image_tokens");
    ExpectContains(SetInputsError(*model, inputs), "pixel_values_videos was supplied without a positive num_image_tokens");

    // Images and a video would both claim the rows that num_image_tokens counts.
    AddPixels(inputs, pixels);
    ExpectContains(SetInputsError(*model, inputs), "the request carries both pixel_values and pixel_values_videos");
  }
  {
    NamedTensors inputs;
    AddAudio(inputs, 5);
    AddPrompt(inputs, 0, 5);
    inputs["audio_sizes"] = MakeTensor<int64_t>({1}, {-5});
    ExpectContains(SetInputsError(*model, inputs), "audio_sizes holds -5");
    inputs.erase("audio_sizes");
    ExpectContains(SetInputsError(*model, inputs), "audio_embeds was supplied without a positive audio_sizes");
  }
  {
    NamedTensors inputs;
    AddAudio(inputs, 5);
    AddPrompt(inputs, 0, 5);
    inputs.erase("audio_embeds");
    ExpectContains(SetInputsError(*model, inputs), "audio_sizes counts 5 tokens, but no audio_embeds was supplied");
  }
}

TEST(NemotronOmniPipelineTest, RejectsMediaTheModelHasNoEncoderFor) {
  // A video encoder alone would load and then drop every video it is given.
  std::string load_error;
  try {
    LoadModel(R"({"model":{"vision":{"filename":""}}})");
  } catch (const std::exception& e) {
    load_error = e.what();
  }
  ExpectContains(load_error, "model.vision.video_filename is set but model.vision.filename is not");

  const auto without_vision = LoadModel(R"({"model":{"vision":{"filename":"","video_filename":""}}})");
  const Pixels pixels{1, 3, 2 * kBlock, 2 * kBlock};
  NamedTensors image;
  AddPixels(image, pixels);
  AddPrompt(image, pixels.NumRows(), 0);
  ExpectContains(SetInputsError(*without_vision, image),
                 "the request carries image or video input (pixel_values), but this model has no encoder for it");

  // An image encoder alone takes images, not the frames of a video.
  const auto without_video = LoadModel(R"({"model":{"vision":{"video_filename":""}}})");
  const Pixels frames{2, 3, 2 * kBlock, 2 * kBlock};
  NamedTensors video;
  AddFrames(video, frames);
  AddPrompt(video, frames.NumVideoRows(), 0);
  for (const auto* model : {without_video.get(), without_vision.get()}) {
    ExpectContains(SetInputsError(*model, video),
                   "the request carries video input (pixel_values_videos), but this model has no encoder for it: "
                   "model.vision.video_filename is not set");
  }
  EXPECT_EQ(SetInputsError(*without_video, image), "");

  const auto without_speech = LoadModel(R"({"model":{"speech":{"filename":""}}})");
  NamedTensors audio;
  AddAudio(audio, 5);
  AddPrompt(audio, 0, 5);
  ExpectContains(SetInputsError(*without_speech, audio),
                 "the request carries audio input (audio_embeds), but this model has no encoder for it");

  // Both still answer text and the media they do have.
  NamedTensors text;
  AddPrompt(text, 0, 0);
  EXPECT_EQ(SetInputsError(*without_vision, text), "");
  EXPECT_EQ(SetInputsError(*without_speech, text), "");
  EXPECT_EQ(SetInputsError(*without_vision, audio), "");
  EXPECT_EQ(SetInputsError(*without_speech, image), "");
}

// Without a vision encoder the embedding model gets empty image features, but only if it is the
// embedding graph that takes them. Here the speech graph has an input of that name instead.
TEST(NemotronOmniPipelineTest, AsksTheEmbeddingGraphWhetherItTakesImageFeatures) {
  const auto model = LoadModel(R"({"model":{
      "vision":{"filename":"","video_filename":""},
      "speech":{"filename":"speech_with_image_features.onnx"},
      "embedding":{"filename":"embedding_without_image_features.onnx"}}})");
  ASSERT_TRUE(model->session_info_.HasInput("image_features"));

  NamedTensors inputs;
  const auto frames = AddAudio(inputs, 5);
  inputs["image_features"] = MakeTensor<float>({1, kHidden}, std::vector<float>(kHidden, 0.0f));
  AddPrompt(inputs, 0, 5);
  const auto prompt = PromptIds(0, 5);

  auto params = CreateGeneratorParams(*model);
  Generator generator{*model, *params};
  generator.SetInputs(inputs);
  const auto audio_rows = EmbeddingsAt(generator, prompt, kAudioToken);
  ASSERT_EQ(audio_rows.size(), static_cast<size_t>(5 * kHidden));
  ExpectRows(audio_rows.data(), ExpectedAudioRows(frames));
}

// The native processor against a PyTorch reimplementation of the image path of the processor
// published with the BF16 checkpoint; the published processor class itself was not run to make
// these values. They are test/images/sheet.png in float32: the 50x22 patch grid of a 487x206
// image, torch.nn.functional.interpolate(mode="bicubic", align_corners=False, antialias=True) of
// the 0..255 RGB image to 800x352, then (x / 255 - mean) / std.
TEST(NemotronOmniProcessorTest, MatchesTheReferenceProcessor) {
  const auto model = LoadModel();
  const auto processor = model->CreateMultiModalProcessor();
  const std::string image_path = MODEL_PATH "../images/sheet.png";
  const std::array<const char*, 1> image_paths{image_path.c_str()};
  const auto images = LoadImages(image_paths);
  const auto inputs = processor->Process("1<image>2", images.get(), nullptr);

  constexpr int64_t kHeight = 352;
  constexpr int64_t kWidth = 800;
  constexpr int64_t kTokens = 275;
  const auto& pixels = inputs->at("pixel_values");
  ASSERT_EQ(pixels->GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(pixels->GetShape(), (std::vector<int64_t>{1, 3, kHeight, kWidth}));
  const float* data = pixels->GetData<float>();

  struct Sample {
    int64_t channel, y, x;
    float value;
  };
  for (const auto& sample : {Sample{0, 0, 0, -1.7729430f}, Sample{1, 7, 13, 1.6996895f}, Sample{2, 351, 799, -1.4593565f},
                             Sample{0, 176, 400, 1.3704479f}, Sample{1, 33, 257, 1.6996895f}, Sample{2, 101, 5, 1.7903955f},
                             Sample{0, 200, 611, 1.9303366f}, Sample{1, 349, 2, 1.6622123f}}) {
    EXPECT_NEAR(data[(sample.channel * kHeight + sample.y) * kWidth + sample.x], sample.value, 1e-4f)
        << "channel " << sample.channel << ", y " << sample.y << ", x " << sample.x;
  }
  const std::array<double, 3> reference_means{1.1571641125306764, 1.3676943276460167, 1.4313151419991064};
  for (int64_t c = 0; c < 3; ++c) {
    double sum = 0.0;
    for (int64_t i = 0; i < kHeight * kWidth; ++i) sum += data[c * kHeight * kWidth + i];
    EXPECT_NEAR(sum / static_cast<double>(kHeight * kWidth), reference_means[static_cast<size_t>(c)], 1e-5)
        << "channel " << c;
  }

  const auto& count = inputs->at("num_image_tokens");
  ASSERT_EQ(count->GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  ASSERT_EQ(count->GetShape(), (std::vector<int64_t>{1}));
  EXPECT_EQ(*count->GetData<int64_t>(), kTokens);

  // <image> becomes <img>, one <image> per feature row, </img>.
  const auto& input_ids = inputs->at("input_ids");
  ASSERT_EQ(input_ids->GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  const std::vector<int32_t> ids{input_ids->GetData<int32_t>(), input_ids->GetData<int32_t>() + input_ids->GetElementCount()};
  EXPECT_EQ(ids, PromptIds(kTokens, 0));

  // What the processor makes is what the pipeline takes.
  auto params = CreateGeneratorParams(*model);
  Generator generator{*model, *params};
  generator.SetInputs(*inputs);
  const auto rows = EmbeddingsAt(generator, ids, kImageToken);
  ASSERT_EQ(rows.size(), static_cast<size_t>(kTokens * kHidden));
  ExpectRows(rows.data(), ExpectedVisionRows(data, 1, 3, kHeight, kWidth));
}

// An encoder exported for fixed-size tiles needs another processor; this one says so instead of
// handing it an image of another size.
TEST(NemotronOmniProcessorTest, RejectsAnEncoderExportedForFixedSizeTiles) {
  const auto model = LoadModel(R"({"model":{"vision":{"filename":"vision_tiles.onnx"}}})");
  const auto processor = model->CreateMultiModalProcessor();
  const std::string image_path = MODEL_PATH "../images/sheet.png";
  const std::array<const char*, 1> image_paths{image_path.c_str()};
  const auto images = LoadImages(image_paths);
  std::string message;
  try {
    processor->Process("1<image>2", images.get(), nullptr);
  } catch (const std::exception& e) {
    message = e.what();
  }
  ExpectContains(message, "the vision encoder takes pixel_values of shape [1, 3, 64, 64]");
  ExpectContains(message, "here [1, 3, 352, 800]");
  ExpectContains(message, "fixed-size tiles is not supported");
}

TEST(NemotronOmniProcessorTest, ChecksThePixelShapeTheEncoderDeclares) {
  EXPECT_NO_THROW(CheckNemotronOmniPixelShape({1, 3, -1, -1}, 352, 800));
  EXPECT_NO_THROW(CheckNemotronOmniPixelShape({-1, 3, -1, -1}, 352, 800));
  EXPECT_NO_THROW(CheckNemotronOmniPixelShape({1, 3, 352, 800}, 352, 800));
  EXPECT_THROW(CheckNemotronOmniPixelShape({1, 3, 512, 512}, 352, 800), std::runtime_error);
  EXPECT_THROW(CheckNemotronOmniPixelShape({1, 3, 352, -1}, 384, 800), std::runtime_error);
  EXPECT_THROW(CheckNemotronOmniPixelShape({1, 6, -1, -1}, 352, 800), std::runtime_error);
  EXPECT_THROW(CheckNemotronOmniPixelShape({3, -1, -1}, 352, 800), std::runtime_error);
}

}  // namespace Generators::test
