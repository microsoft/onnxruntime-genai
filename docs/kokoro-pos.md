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

The future Kokoro model should own the tagger and override
`Model::CreateMultiModalProcessor()` to return a wrapper constructed from a
`KokoroTTSProcessor`. The processor keeps the model alive; the tagger borrows it.
Request parameters are not stored in the model-owned helper, avoiding an
ownership cycle.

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

The ordinary GenAI text tokenizer is not constructed for this path.
Tokenizer-dependent decoding APIs report an error rather than dereferencing a
missing tokenizer. Existing processors retain their original dispatch.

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

Prepare the normal Extensions English G2P assets and fixtures first, then copy
them into the ignored GenAI model-data tree:

```powershell
New-Item -ItemType Directory -Force test\models\kokoro-g2p\g2p
Copy-Item C:\onnxruntime-extensions\test\data\g2p_english\* test\models\kokoro-g2p\g2p -Recurse -Force
Copy-Item C:\onnxruntime-extensions\test\data\kokoro_config.json test\models\kokoro-g2p -Force
cmake --build build --config Release --target kokoro_preprocessing_tests
ctest --test-dir build -C Release -R "^KokoroPreprocessingTests$" --output-on-failure
```

The focused tests compare real POS labels and both accents' final IDs against
independent reference fixtures, and check request isolation, ownership, empty and
invalid inputs, session/run overrides, and configuration path validation.
Real-model cases explicitly skip when the prepared assets are missing.

The test binary uses the shared native harness, including `--ep_dir` plugin
registration. CTest selects the CPU cases locally. CUDA and WebGPU cases are
always compiled and registered, regardless of build flags; GPU CI selects the
appropriate case explicitly:

```powershell
.\build\Release\kokoro_preprocessing_tests.exe --ep_dir .\ort\ep --gtest_filter="ExecutionProviders/SpacyPosProviderTests.ReturnsCpuReadableScores/CUDA"
.\build\Release\kokoro_preprocessing_tests.exe --ep_dir .\ort\ep --gtest_filter="ExecutionProviders/SpacyPosProviderTests.ReturnsCpuReadableScores/WebGPU"
```

Selecting a provider case with staged model data but an unavailable or broken EP
fails the test; it does not skip or switch to the other provider. Missing model
data retains the same prerequisite-skip convention as the existing VAD tests.
