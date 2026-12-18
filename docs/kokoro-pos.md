# Kokoro POS preprocessing

The native `KokoroTTSProcessor` prepares text inputs through the Extensions G2P
API. It does not implement Kokoro synthesis, voice selection, speed inputs, or
waveform output. There is deliberately no registered `kokoro` model type until
the main model implementation exists.

## Components

- `SpacyPosTagger` initializes and reuses an auxiliary ONNX session through the
  owning model's session helpers.
- `SpacyPosTaggerState` is request-local execution state. It owns tensor bindings,
  scores, and run options, not recurrent linguistic history.
- `KokoroTTSProcessor` calls `PreparePOSFeatures`, runs the tagger, obtains scores
  through `GetPOSScores()`, and passes them to Extensions' `Compute`.

The normal multimodal factory receives the parent `Model` and constructs
`KokoroTTSProcessor` for the `kokoro` processor entry. The processor owns its
`SpacyPosTagger` and retains the parent model's lifetime, like a streaming
processor with VAD. The main model does not own the processor or the POS helper.
No processor injection or virtual processor-creation override is required.
Other processors retain their configuration/session-metadata constructors.

The public processor-creation API remains const. Session creation is logically
const, and POS options reuse the common configuration/provider helpers without
changing the parent model's primary execution device. Each request retains its
POS session and parent model so execution state can safely outlive the processor.
The helper does not retain request parameters, avoiding an ownership cycle.

The neural network's layers, learned weights, and tensor shapes are defined in
`tagger.onnx`.
`SpacyPosTagger::Initialize()` loads that graph and validates its I/O contract;
it does not rebuild the network in C++. `CreateGeneratorParams()` creates only
execution settings. The actual forward pass is
`SpacyPosTaggerState::Run()` -> `State::Run(pos_session_)` -> ORT session execution.
VAD uses the same approach: its C++ shapes describe audio and recurrent-state
buffers, not manually implemented network layers.

## Configuration

These are additional sections of `genai_config.json`, not a complete synthesis
model configuration:

```json
{
  "model": {
    "pos_tagger": {
      "filename": "g2p/tagger.onnx",
      "session_options": {
        "intra_op_num_threads": 1
      }
    },
    "kokoro": {
      "g2p_resources": "g2p",
      "vocab_config": "config.json",
      "lang_code": "en-US",
      "fallback": true,
      "inputs": {
        "tokens": "tokens"
      }
    }
  }
}
```

Paths are relative to the model directory and use existing configuration path
validation. Deploy the matching POS model, linguistic data, and the Kokoro
checkpoint's `config.json` (vocabulary and context length) alongside the model,
like its other supplemental resources. `lang_code` defaults to `en-US`; `en-GB`
is also supported. Tags are case-insensitive, and unsupported tags are rejected
during preprocessing initialization.

`fallback` defaults to `true`: words that the dictionaries and rules cannot
resolve use eSpeak NG. The application must set `ORTGENAI_ESPEAK_LIBRARY_PATH`
to an absolute path to its trusted eSpeak NG library; the model supplies only
the matching eSpeak data and version, never the library path. Set `fallback` to
`false` to use the dictionaries and rules alone; unresolved words then
contribute no phoneme IDs, as in Kokoro without eSpeak. `OgaShutdown()` unloads
eSpeak, so destroy GenAI objects and call it before unloading the runtime.

POS-specific `session_options` override the decoder's settings. If absent, the
tagger follows VAD's convention and inherits decoder session options.
`run_options` are also supported. Configured EPs are not restricted to CPU;
provider availability and graph compatibility must be verified for the deployed
runtime. POS execution does not use decoder graph capture or multi-profile
decoding.

Features use CPU storage and ordinary ORT execution returns CPU-readable scores,
performing device transfers when needed. No custom GPU readback or datatype
conversion is required.

| Value | Type and shape |
|---|---|
| POS `features` | `int64[N,6,4]` |
| POS `scores` | `float32[N,50]` |
| Returned nominal `tokens` | `int64[1,M+2]` |

`N` counts lexical tokens; `M` counts mapped phoneme IDs. Extensions selects tags,
resolves pronunciations, applies the Kokoro vocabulary, and adds boundary IDs.
An empty request skips POS inference and returns a `[1, 2]` tensor with values
`{0, 0}`. Future synthesis must skip such requests rather than run on the two
boundary IDs.

The processor accepts one prompt string or a one-element prompt list. It rejects
media inputs, batching, malformed text, and missing/incompatible resources.
There is no heuristic POS fallback, chunking, or truncation.

The multimodal wrapper retains an unloaded internal tokenizer to satisfy the
existing processor interface. Kokoro ignores it, and standalone tokenizer
creation rejects Kokoro instead of returning an unusable tokenizer. Reuse the
processor across requests so its POS session and G2P tables are reused.

An empty prompt list follows the existing wrapper convention and is treated
as empty text, producing the same boundary IDs as an empty prompt string.

The returned nominal key is always `tokens`, mapped to `model.kokoro.inputs.tokens`.
It is not the reserved `input_ids` key, whose existing generator handling expects
`int32`.

## Local development and tests

Until the Extensions G2P changes are merged and the normal dependency pin is
updated, configure GenAI with the existing FetchContent source override pointing
at an Extensions checkout containing both the G2P API and current main changes:

```powershell
cmake -S . -B build -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME_EXTENSIONS=C:\onnxruntime-extensions
```

Model-dependent tests are opt-in. Point `--model_path` at an existing Kokoro
model directory containing `g2p/tagger.onnx`, its matching G2P resources, and
Kokoro's `config.json`. Tests read the fixed reference cases
(`test/data/g2p_english_cases/sentences.json`) from the Extensions checkout, not
the model directory:

```powershell
$env:ORTGENAI_ESPEAK_LIBRARY_PATH = 'C:\trusted-runtime\espeak-ng.dll'  # Optional; eSpeak tests skip without it.
cmake --build build --config Release --target engine_unit_tests
.\build\Release\engine_unit_tests.exe --model_path C:\models\kokoro --gtest_filter="KokoroPreprocessing.*:KokoroProcessorConfiguration.*"
```

The focused tests compare real POS labels and both accents' final IDs against
independent reference fixtures, and check request isolation, ownership, empty and
invalid inputs, session/run overrides, and configuration path validation.
Model-dependent cases skip without `--model_path`; an explicit incomplete path
fails. No CI job currently stages a Kokoro model.

These white-box tests run in the existing `engine_unit_tests` executable. Its
shared harness registers EP plugins from `--ep_dir` before running tests.
The score/readback test exercises CPU plus registered CUDA/WebGPU devices.
Once CI stages the assets, it can require the expected provider explicitly:

```powershell
.\build\Release\engine_unit_tests.exe --model_path C:\models\kokoro --ep_dir .\ort\ep --require_kokoro_ep WebGPU --gtest_filter="KokoroPreprocessing.*:KokoroProcessorConfiguration.*"
```

With `--require_kokoro_ep WebGPU` or `cuda`, the runner requires the test to pass
and record that provider. This checks execution of an ORT session configured
with the provider, not placement of every node.
