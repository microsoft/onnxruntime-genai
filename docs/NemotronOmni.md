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
- `image_features` may be declared with rank 2 or rank 3. Other ranks are rejected.
- Vision and speech encoder runs are never captured as a CUDA graph, whatever
  `enable_cuda_graph` says in the encoder's provider options: their input and output buffers change
  from request to request.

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
For an export made for such a processor, whose image encoder declares a fixed height and width,
`ProcessImages` fails with an error that says so. Prepare `pixel_values` and `num_image_tokens`
yourself for those exports and pass them as named tensors.

## Audio and video: named tensors

Set these on an `OgaNamedTensors` together with `input_ids` and pass it to
`OgaGenerator::SetInputs`.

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

The number of placeholder tokens in `input_ids` must equal the counts.

## Tests

`test/cpp/nemotron_omni_pipeline_test.cpp` runs the pipeline on `test/models/nemotron-omni`, a
package of small graphs whose feature rows can be computed from their inputs. It is generated by
`test/python/create/create_dummy_nemotron_omni_models.py`.
