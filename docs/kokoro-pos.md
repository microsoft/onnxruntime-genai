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
`tagger.onnx`, exported by Extensions' `tools/g2p/prepare.py::export_tagger`.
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
      "vocab_config": "kokoro_config.json",
      "british": false,
      "inputs": {
        "tokens": "tokens"
      }
    }
  }
}
```

Paths are relative to the model directory and use existing configuration path
validation. Deploy the POS model and linguistic resources from the same
Extensions preparation run. Resources include dictionaries, tokenizer/Unicode
data, and the native eSpeak library/data and its licensing notices.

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
An empty request skips POS inference and produces IDs `[0,0]`.

The processor accepts one prompt string or a one-element prompt list. It rejects
media inputs, batching, malformed text, and missing/incompatible resources.
There is no heuristic POS fallback, chunking, or truncation.

The ordinary GenAI tokenizer object is retained, but `model.type = "kokoro"`
leaves its backend unloaded. It does not read tokenizer files or allocate
vocabulary tables. `KokoroTTSProcessor` implements the existing
`Process(const Tokenizer&, const Payload&)` interface and ignores the unused
tokenizer. There is no tokenizer-free constructor or processing overload.
Nonempty text encoding/decoding and tokenizer-stream creation report errors
instead of silently pretending to tokenize. Existing processors retain their
original dispatch.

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

Use an existing English G2P deployment containing the matching POS graph and
linguistic/eSpeak resources. Copy those resources and the fixed, checked-in
Extensions test cases into the ignored GenAI model-data tree; no resource or
fixture generation is required:

```powershell
New-Item -ItemType Directory -Force test\models\kokoro-g2p\g2p
Copy-Item C:\onnxruntime-extensions\test\data\g2p_english\* test\models\kokoro-g2p\g2p -Recurse -Force
Copy-Item C:\onnxruntime-extensions\test\data\g2p_english_cases\*.json test\models\kokoro-g2p\g2p -Force
Copy-Item C:\onnxruntime-extensions\test\data\kokoro_config.json test\models\kokoro-g2p -Force
cmake --build build --config Release --target engine_unit_tests
.\build\Release\engine_unit_tests.exe --gtest_filter="KokoroPreprocessing.*:KokoroProcessorConfiguration.*"
```

The focused tests compare real POS labels and both accents' final IDs against
independent reference fixtures, and check request isolation, ownership, empty and
invalid inputs, session/run overrides, and configuration path validation.
Real-model cases explicitly skip when the prepared assets are missing.

These white-box tests run in the existing `engine_unit_tests` executable. Its
shared harness registers EP plugins from `--ep_dir` before running tests.
The score/readback test exercises CPU plus every registered CUDA/WebGPU plugin,
without build-flag skips or a separate executable. CI's existing Engine test
invocations therefore run the matching providers:

```powershell
.\build\Release\engine_unit_tests.exe --ep_dir .\ort\ep --gtest_filter="KokoroPreprocessing.*:KokoroProcessorConfiguration.*"
```

Each exercised provider is recorded in the test result properties. Once a plugin
is registered, its session or inference failures fail the test rather than
retrying on another provider. Missing model data retains the same
prerequisite-skip convention as the existing VAD tests.
