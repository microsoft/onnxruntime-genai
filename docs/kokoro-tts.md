# Kokoro text-to-speech

The `kokoro` model type synthesizes speech with
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). Text goes through the
English G2P preprocessing described in [kokoro-pos.md](kokoro-pos.md), and the
standard `Generator` turns the resulting phoneme IDs into audio in one
inference pass. The output is mono signed 16-bit little-endian PCM
(`pcm_s16le`) at 24 kHz.

## Usage

```python
import onnxruntime_genai as og

model = og.Model("kokoro")
processor = model.create_multimodal_processor()

inputs = processor("Hello from ONNX Runtime GenAI.")
generator = og.Generator(model, og.GeneratorParams(model))
generator.set_runtime_option("voice", "af_heart")  # Optional; defaults to model.kokoro.default_voice
generator.set_runtime_option("speed", "1.0")       # Optional; 0.25 to 4.0
generator.set_inputs(inputs)
while not generator.is_done():
    generator.generate_next_token()
audio = generator.get_output("audio")  # numpy int16 array, 24 kHz mono
```

[kokoro-tts.py](../examples/python/kokoro-tts.py) writes the result to a WAV
file. C and C++ callers use the same sequence: `OgaProcessorProcessImages` (or
`OgaMultiModalProcessor::ProcessImages`) with the text and no images,
`OgaGenerator_SetRuntimeOption`, `OgaGenerator_SetInputs`, the
`IsDone`/`GenerateNextToken` loop, and `OgaGenerator_GetOutput(generator, "audio", ...)`.

A generator synthesizes one input. Create a new generator for each request;
the model, its sessions, voices, and the processor are reused.

## Generation

- `SetInputs` takes the processor's output. The phoneme IDs, voice, and speed
  are fixed once synthesis starts.
- Each request needs exactly one `GenerateNextToken` call, which runs the
  synthesis model once. `IsDone` then returns true.
- Text with nothing to pronounce (empty, or only unresolved words) skips
  synthesis: `IsDone` is true right after `SetInputs`, and `audio` is empty.
- There is no chunking. The processor rejects text whose phonemes exceed the
  checkpoint's single-pass limit (510 for the published config) before
  synthesis runs.

Kokoro's voice packs hold one 256-value style vector per phoneme count. Like
Kokoro's Python `KPipeline.infer`, which uses `pack[len(ps) - 1]`, synthesis
uses the row for the number of phonemes minus one. Misaki's English phonemes
are all in Kokoro's vocabulary, so this is also the number of mapped IDs
minus one. The ONNX community example and kokoro.js select one row later.

`speed` divides the predicted phoneme durations inside the model; 2.0
produces roughly half as many samples. Like Kokoro-FastAPI, the accepted range
is 0.25 to 4.0.

## Outputs

| Name | Type and shape | Contents |
|---|---|---|
| `audio` | `int16[num_samples]` | Mono `pcm_s16le` at 24 kHz |
| `waveform` | `float32[1, num_samples]` | The synthesis model's raw output |

`audio` is computed from `waveform` like Kokoro-FastAPI's int16 conversion:
each sample is multiplied by 32767, clipped to [-32768, 32767], and truncated
toward zero. The model's output can exceed [-1, 1], so clipping matters. A NaN
sample is an error. `GetOutput` returns copies owned by the caller.

Token APIs do not apply: `AppendTokens`, `GetNextTokens`, `GetLogits`,
`SetLogits`, `RewindTo`, and `SetModelInput` report errors, and the sequence
count is zero. `TokenCount` reports the number of phoneme IDs received,
including the two boundary IDs.

## Runtime options

Set these with `SetRuntimeOption` before `GenerateNextToken`:

| Key | Value |
|---|---|
| `voice` | A voice ID from `model.kokoro.voices` (case-sensitive) |
| `speed` | A number from 0.25 to 4.0, parsed independently of the locale |
| `terminate_session` | `1` cancels the request, as for other models |

Unknown voices, out-of-range speeds, and changes after synthesis are errors.

The language is not a runtime option. It is the model's `model.kokoro.lang_code`
(`en-US` or `en-GB`), so configure voices meant for that accent.

## Model directory

```text
kokoro/
  genai_config.json
  kokoro.onnx           synthesis model
  config.json           Kokoro checkpoint config: vocabulary and context length
  voices/af_heart.bin   voice packs
  g2p/                  POS model and linguistic resources
```

```json
{
  "model": {
    "type": "kokoro",
    "decoder": {
      "filename": "kokoro.onnx",
      "session_options": {
        "provider_options": []
      }
    },
    "pos_tagger": {
      "filename": "g2p/tagger.onnx"
    },
    "kokoro": {
      "g2p_resources": "g2p",
      "vocab_config": "config.json",
      "lang_code": "en-US",
      "default_voice": "af_heart",
      "voices": {
        "af_heart": "voices/af_heart.bin",
        "am_adam": "voices/am_adam.bin"
      }
    }
  }
}
```

The synthesis model is `model.decoder.filename`, so the usual session and
provider options (including `OgaConfigAppendProvider`) apply to it. The POS
tagger inherits them unless `model.pos_tagger.session_options` is set. No
`context_length` is needed: the phoneme limit comes from Kokoro's
`config.json`.

The model must have exactly three inputs and a float32 output. Their default
names match the published
[ONNX export](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) and
can be overridden:

| Setting | Default | Graph value |
|---|---|---|
| `model.kokoro.inputs.tokens` | `input_ids` | `int64[1, N]` phoneme IDs, including both boundary IDs |
| `model.kokoro.inputs.style` | `style` | `float32[1, 256]` style vector |
| `model.kokoro.inputs.speed` | `speed` | `float32[1]` |
| `model.kokoro.outputs.waveform` | `waveform` | float32 samples |

Package that export's `onnx/model_quantized.onnx` with its remaining float32
convolution weights stored as float16. It is an 8-bit dynamic quantization of
`onnx/model.onnx`: 96% of its weights are 8-bit, and the graph computes in
float32 between those layers. Store the weights of its six unquantized learned
convolution layers (five `ConvTranspose` layers and the final `Conv`, about
3 million values) as float16 initializers, each followed by a `Cast` back to
float32 under the original name. Keep everything else in float32, including the
quantization scales and the inverse-STFT layer's fixed basis. ONNX Runtime folds
the casts back into float32 weights when it loads the model, so this saves 6 MB
without changing load or run time; the output differs only by the float16
rounding of those weights.

Don't use `onnx/model_q8f16.onnx`. It converts each 8-bit layer's int32 result
to float16 before scaling it, and many of those results overflow float16: on
ARM64 every predicted duration becomes zero and the run fails. On x64, ONNX
Runtime 1.23 and later crash while optimizing it
([microsoft/onnxruntime#28392](https://github.com/microsoft/onnxruntime/issues/28392)).

Each voice file is that export's raw little-endian float32 voice pack: whole
rows of the style size (510 rows of 256 values for the published voices). Voices
are loaded and validated when the model is created. `default_voice` must name
one of them.

## Tests

Synthesis tests run in `engine_unit_tests`. Model-free tests cover the PCM
conversion, speed parsing, voice loading, and configuration. The others need
`--model_path` pointing at a complete Kokoro model directory, laid out as
above:

```powershell
.\build\Release\engine_unit_tests.exe --model_path C:\models\kokoro --gtest_filter="Kokoro*"
```

They check one-pass synthesis through the public API, the style row against a
direct ONNX Runtime run, speed and voice effects, option validation, text with
nothing to pronounce, the single-pass limit, cancellation, and concurrent
generators. Without `--model_path` they skip; an incomplete directory fails.
