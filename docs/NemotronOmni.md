# Nemotron Omni (`nemotron_h_omni`)

`model.type: "nemotron_h_omni"` runs a Nemotron Omni export as a multimodal pipeline: a vision
encoder and an optional speech encoder produce feature rows, the embedding model writes them at
their placeholder tokens, and the decoder generates text.

Text and one image per request go through the native processor. Audio and video have no native
processor: the caller prepares the tensors and passes them to the generator by name.

## Package layout

| `genai_config.json` field | Graph | Needed for |
|---|---|---|
| `model.decoder.filename` | decoder | everything |
| `model.embedding.filename` | embedding | everything |
| `model.vision.filename` | vision encoder | images, or video (see below) |
| `model.speech.filename` | speech encoder | audio |

A request that carries media for an encoder the package does not have is an error. It is not
answered as if it were text.

### Video

`model.vision` is one encoder, so a model takes images or video, not both. The published export's
`genai_config.json` names its image encoder. It comes with `video_overlay.json`, a config overlay
that swaps its video encoder, `video.onnx`, in for `model.vision` and gives
`model.vision.inputs.pixel_values` the name of that graph's input:

```json
{ "model": { "vision": { "filename": "video.onnx", "inputs": { "pixel_values": "pixel_values_videos" } } } }
```

Apply the overlay to the config before creating the model (`OgaConfigOverlay`). A model created
that way takes the frames of a video as `pixel_values_videos`, passed as a named tensor; create a
second model without the overlay for images. `ProcessImages` with an image fails on it with an
error that says so: the video encoder pairs consecutive frames, and one image is not a clip.

## Graph contracts

Every encoder returns rows of the decoder's hidden width, one per placeholder token. The embedding
model takes them as `[rows, hidden]`.

| Graph | Inputs | Output |
|---|---|---|
| image encoder | `pixel_values` `[1, 3, H, W]` or `[N, 3, H, W]` | `image_features` `[rows, hidden]` or `[N, rows per image, hidden]` |
| video encoder, in the place of the image encoder | `pixel_values_videos` `[2 * tubelets, 3, H, W]`: the RGB frames of a clip, which the graph pairs into tubelets | `image_features`, as above |
| speech encoder | `audio_embeds` `[1, frames, mels]`, `audio_attention_mask` `[1, frames]` | `audio_features` `[rows, hidden]` |
| embedding | `input_ids`, `image_features`, `audio_features` | `inputs_embeds` |

The names are the defaults; `model.vision.inputs`, `model.vision.outputs`, `model.speech.inputs`,
`model.speech.outputs` and `model.embedding.inputs` rename them.

- The vision encoder takes its pixels under the name `model.vision.inputs.pixel_values` gives its
  input: `pixel_values` by default, `pixel_values_videos` with the video overlay. Images and video
  frames are both `[N, 3, H, W]`, so their shape does not tell them apart.
- The pixels must have the channel count the encoder declares. A video encoder that takes two
  frames stacked into six channels, one tubelet per run, is not supported.
- An encoder that declares a leading dimension of 1 for its pixels is run once per slice, and the
  rows are concatenated in slice order. Every slice must return the same number of rows. An encoder
  with a symbolic leading dimension, as the video encoder has, takes all slices in one run.
- Every input of the vision encoder is bound from the request, and an encoder input the request
  does not supply is an error.
- `image_features` may be declared with rank 2 or rank 3. Other ranks are rejected. Rank 3 is
  `[slices, rows per slice, hidden]` with one slice of rows for each slice of pixels, so it needs
  an encoder that keeps the slice count. An encoder that merges slices, as a video encoder that
  pairs two frames into one tubelet does, must return rank 2, `[rows, hidden]`; the published
  video encoder does.
- Vision and speech encoder runs are never captured as a CUDA graph: their input and output
  buffers change from request to request. The encoder sessions are created with
  `enable_cuda_graph` off, whatever the config says, and every encoder run carries
  `gpu_graph_id` `-1`, whatever the encoder's `run_options` say.

## Images: the native processor

`OgaMultiModalProcessor::ProcessImages(prompt, images)` takes one image and a prompt with one
`<image>` marker. It returns `input_ids`, `pixel_values` `[1, 3, H, W]` and `num_image_tokens`.

The processor implements the dynamic-resolution image path of the processor published with the BF16
checkpoint:

1. The image is resized to its own grid of 16x16 patches, between 1024 and 13312 patches, keeping
   the aspect ratio, with both sides a multiple of 2.
2. The resize is an antialiased bicubic interpolation of the RGB image, followed by
   `(x / 255 - mean) / std` with the CLIP mean and standard deviation.
3. The image takes `patches / 4` tokens. `<image>` in the prompt becomes `<img>`, that many
   `<image>` tokens, and `</img>`.

It fits an export whose image encoder accepts any `H` and `W` and was exported with that processor.
It does not implement a processor that cuts an image into fixed-size tiles and adds a thumbnail.

`ProcessImages` compares the tensor it made with the shape the image encoder declares for its
pixels, and fails when a fixed dimension differs. That catches a size the graph cannot take. It
does not tell which processor an export was made for: a graph made for tiles passes when its
dimensions are symbolic, or happen to equal those of the resized image. Check which processor the
export expects before using `ProcessImages`. For an export made for another processor, prepare
`pixel_values` and `num_image_tokens` yourself and pass them as named tensors.

## Audio and video: named tensors

Set these on an `OgaNamedTensors` together with `input_ids` and pass it to
`OgaGenerator::SetInputs`. Media and its prompt go in one call: media without `input_ids` is
refused.

| Name | Type and shape | Meaning |
|---|---|---|
| `input_ids` | int32 `[1, length]` | The prompt, with one placeholder token per feature row |
| `pixel_values` | the image encoder's float type, `[N, 3, H, W]` | Images |
| `pixel_values_videos` | the video encoder's float type, `[2 * tubelets, 3, H, W]` | On a model created with the video overlay: the RGB frames of a video, in order. The caller makes the count even, repeating the last frame |
| `num_image_tokens` | int64, any shape | Rows the vision encoder returns; the sum is used |
| `audio_embeds` | the encoder's float type, `[1, frames, mels]` | Audio features |
| `audio_attention_mask` | the encoder's type, `[1, frames]` | Valid frames |
| `audio_sizes` | int64, any shape | Rows the speech encoder returns; the sum is used |

The count tensors decide how large the feature buffers are and whether an encoder runs, so they
are checked before anything is allocated:

- they must be int64 tensors in CPU memory;
- no element may be negative, and the sum may not exceed `model.context_length`;
- the pixels of the vision encoder (`pixel_values`, or `pixel_values_videos` with the video
  overlay) need a positive `num_image_tokens`, and a positive `num_image_tokens` needs the pixels;
  the same holds for `audio_embeds` and `audio_sizes`;
- with slices run one at a time, `num_image_tokens` must divide evenly over the slices.

The prompt is checked against the counts before any encoder runs. `input_ids` must hold exactly
`num_image_tokens` image placeholder tokens and `audio_sizes` audio placeholder tokens: too few
is an error, too many is an error, and so is a placeholder in a request without that media. The
placeholder tokens are `<image>` and `<so_embedding>`, looked up in the tokenizer when the model
is created. `model.image_token_id` and `model.audio_token_id` in `genai_config.json` name other
ids. A package that has neither, no tokenizer files and no ids in its config, is not checked.

Every input an encoder takes must be in the request, in the element type and the shape the
encoder's graph declares: for the published speech encoder, `audio_embeds` and
`audio_attention_mask`. The slice count of the pixels is the exception when the encoder is run
once per slice.

Three more rules hold for a request with media:

- It comes with its prompt. `SetInputs` refuses media without `input_ids` in the same call. For
  media set one tensor at a time with `OgaGenerator::SetModelInput`, pass the prompt as
  `input_ids` to `SetInputs`; `AppendTokens` refuses it before it adds a token.
- It goes with the first inputs of a generator. `SetInputs` refuses media on a generator that
  already has inputs; later turns are text.
- It needs `num_beams` 1. The feature rows are made for one sequence, and beam search repeats the
  placeholders for every beam.

All of the above is checked in `SetInputs` before the request is kept. A request refused there
leaves nothing behind: the same generator takes a corrected request, or plain text, as its first
inputs. Two errors come later than that:

- An error from a graph while it runs, such as an `audio_sizes` that is not the number of rows
  the speech encoder returns. The prompt is in the generator's sequence by then. Create a new
  generator.
- A placeholder token in text passed with `AppendTokens`, which has no media. The text is in the
  sequence when it is checked. Call `RewindTo(0)` on the generator before appending the prompt
  without the placeholder.

### Example: audio

This runs on the published export. Its speech encoder takes log-mel features as FP16
`[1, frames, 128]` with an int64 mask `[1, frames]` and returns `ceil(frames / 8)` rows, and the
prompt holds that many `<so_embedding>` tokens between `<so_start>` and `<so_end>`. The tensors
must be contiguous.

```python
import json

import librosa
import numpy as np
import onnxruntime_genai as og
from transformers import ParakeetFeatureExtractor

model = og.Model("path/to/model")  # the folder that holds genai_config.json
tokenizer = og.Tokenizer(model)

waveform, _ = librosa.load("speech.wav", sr=16000, mono=True)
extractor = ParakeetFeatureExtractor(sampling_rate=16000, feature_size=128)
features = extractor([waveform], sampling_rate=16000, return_tensors="np")
audio_embeds = np.ascontiguousarray(features["input_features"], dtype=np.float16)
audio_attention_mask = np.ascontiguousarray(features["attention_mask"], dtype=np.int64)
rows = -(-audio_embeds.shape[1] // 8)  # ceil(frames / 8)

audio = "<so_start>" + "<so_embedding>" * rows + "<so_end>"
messages = [{"role": "user", "content": audio + "\nTranscribe the audio."}]
prompt = tokenizer.apply_chat_template(json.dumps(messages), add_generation_prompt=True)
input_ids = np.asarray([tokenizer.encode(prompt)], dtype=np.int32)

inputs = og.NamedTensors()
inputs["input_ids"] = input_ids
inputs["audio_embeds"] = audio_embeds
inputs["audio_attention_mask"] = audio_attention_mask
inputs["audio_sizes"] = np.asarray([rows], dtype=np.int64)

params = og.GeneratorParams(model)
params.set_search_options(max_length=input_ids.shape[1] + 512)
generator = og.Generator(model, params)
generator.set_inputs(inputs)  # the first inputs of this generator: the prompt and its audio

stream = tokenizer.create_stream()
while not generator.is_done():
    generator.generate_next_token()
    print(stream.decode(generator.get_next_tokens()[0]), end="", flush=True)
```

Video follows the same steps on a model created with the video overlay. The frames go in as
`pixel_values_videos`, FP16 `[2 * tubelets, 3, H, W]`, resized and normalized as images are, and
`num_image_tokens` counts `tubelets * (H / 16) * (W / 16) / 4` rows. In the prompt each tubelet
is `<img>`, its `(H / 16) * (W / 16) / 4` `<image>` tokens, and `</img>`.

## Tests

`test/cpp/nemotron_omni_pipeline_test.cpp` runs the pipeline on `test/models/nemotron-omni`, a
package of small graphs whose feature rows can be computed from their inputs. It is generated by
`test/python/create/create_dummy_nemotron_omni_models.py`.
