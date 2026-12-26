# Model packages

onnxruntime-genai can load models from an ONNX Runtime *model package* directory in
addition to the traditional flat model directory. A package bundles multiple build
*variants* of the same model — for example builds targeting different hardware or
compiled with different execution-provider flags — and lets ONNX Runtime pick the variant
that best matches the local hardware at load time. Files that are common across variants,
such as tokenizer or processor configuration, can live in a sibling directory and be
referenced from each variant's configuration with a path scheme.

Model package support requires building against ONNX Runtime 1.31 or newer and
loading a runtime that exposes the stable `OrtModelPackageApi`. Builds using older
ONNX Runtime headers continue to support flat model directories.

## Package layout

A model package is a directory containing a top-level `manifest.json`. The package owns a
single component that holds the variants onnxruntime-genai loads. By convention the
component is named `model`. The component is declared inline in the manifest, so its
variant directories sit directly at the package root. Each variant has its own directory
containing a complete `genai_config.json` along with the ONNX graph files and any other
per-variant assets. Files shared across variants (such as tokenizer assets) live in a
content-addressed `shared_assets/sha256-<hex>/` directory and are referenced with the
`sha256:` scheme.

```
my-model.ortpackage/
├── manifest.json
├── openvino-1/
│   ├── genai_config.json
│   ├── model.onnx
│   └── model.onnx.data
├── openvino-2/
│   ├── genai_config.json
│   ├── model.onnx
│   └── model.onnx.data
└── shared_assets/
    └── sha256-<hex>/
        ├── tokenizer.json
        └── processor_config.json
```

The shape of `manifest.json` and the variant declarations follows the ONNX Runtime model
package specification. The minimum needed for onnxruntime-genai is a single inline
component named `model`:

```jsonc
// manifest.json
{
  "schema_version": "1.0",
  "components": {
    "model": {
      "variants": {
        "openvino-1": {
          "ep": "OpenVINOExecutionProvider",
          "device": "npu",
          "compatibility_string": "<compat-string-1>"
        },
        "openvino-2": {
          "ep": "OpenVINOExecutionProvider",
          "device": "npu",
          "compatibility_string": "<compat-string-2>"
        }
      }
    }
  }
}
```

Each variant's directory defaults to its name (`openvino-1`, `openvino-2`) relative to the
package root; declare `variant_directory` on a variant to override that.

In this example both variants target the same execution provider but compile for
different hardware or software versions. The OpenVINO EP scores each variant's `compatibility_string` at load time and ORT selects the highest-scoring match — callers do
not need to know which build is best for their machine.

Each variant directory must contain a `genai_config.json` describing the model to
onnxruntime-genai. Variant directories are otherwise self-contained: they may hold the
ONNX graph, external weights, custom op libraries, LoRA adapters, and any other files
specific to that build. Files that are identical across variants can instead live in a
content-addressed shared asset and be referenced with the `sha256:` scheme (see below),
which lets multiple variants share a single on-disk copy.

## Sharing tokenizer and processor files across variants

Tokenizer assets and processor configuration are typically identical across variants of a
model. Rather than duplicating them in every variant directory, store them once as a
content-addressed *shared asset* and reference them from each variant's `genai_config.json`
using the `sha256:` path scheme.

A shared asset is a directory under the package's `shared_assets/` area named
`sha256-<hex>`, where `<hex>` is the asset's content digest. ONNX Runtime owns the
shared-asset model: it discovers `shared_assets/sha256-<hex>/` directories at load time and
can remap a digest to a custom or external directory through a `shared_assets` override in
the manifest. Referencing an asset by digest therefore resolves to the right location even
when the manifest overrides it.

Set `model.tokenizer_dir` to the asset's `sha256:` URI. An optional `/`-separated tail
selects a subdirectory within the asset.

```jsonc
// openvino-1/genai_config.json
{
  "model": {
    "type": "phi",
    "tokenizer_dir": "sha256:<hex>",
    ...
  },
  "search": {}
}
```

If `tokenizer_dir` is left unset the tokenizer files are looked up alongside
`genai_config.json` exactly like a flat (non-package) model directory.

Processor-specific configuration (`model.vision.config_filename`,
`model.speech.config_filename`) is intentionally left per-variant: those files are small
and keeping them next to the ONNX graphs avoids needing a shared asset for them.

## Path scheme

`model.tokenizer_dir` accepts either a plain path or a scheme-prefixed value. Resolution is
performed by ONNX Runtime's model package resolver:

| Form | Resolution |
| --- | --- |
| *(empty)* | Treated as the variant directory (the directory containing `genai_config.json`). |
| `sha256:<hex>` or `sha256:<hex>/<tail>` | A content-addressed shared asset. Resolves to the asset's directory (honoring manifest `shared_assets` overrides), optionally joined with the confined tail. Only valid when loading from a model package. |
| Any other value | A relative path resolved against the variant directory, with portable-layout confinement (no absolute paths, no `..`). |

## Loading a package

### Python

```python
import onnxruntime_genai as og

# Auto-detects the execution provider when the package declares only one across its
# variants. ORT still picks among multiple variants of the same EP using their
# compatibility strings, so a single Model() call resolves to the right build for the
# local hardware.
model = og.Model("./my-model.ortpackage")

# Multiple execution providers across the variants: load an OgaConfig with an explicit
# ep, then create the Model from it. Passing ep with a flat (non-package) directory is
# rejected.
config = og.Config.from_package_ep("./my-model.ortpackage", "openvino")
model = og.Model(config)
```

The execution provider name accepts the short form used in `genai_config.json`
(`"cuda"`, `"dml"`, `"openvino"`, ...) or the full ONNX Runtime name
(`"CUDAExecutionProvider"`, `"DmlExecutionProvider"`, ...).

### DML graph capture

DirectML decoder sessions use graph capture by default. On devices or drivers where
captured-command-list replay produces incorrect results, it can be disabled per model
through the DML provider options:

```json
{
  "model": {
    "decoder": {
      "session_options": {
        "provider_options": [
          { "dml": { "enable_graph_capture": "0" } }
        ]
      }
    }
  }
}
```

The value `"0"` disables graph capture. Any other value preserves the default
enabled behavior. When the decoder uses the non-shared-buffer KV-cache path,
DirectML allocates its initial zero-length placeholders with one position; the
placeholders are replaced with the actual sequence length before inference.
Other execution providers are unaffected.
This setting is a GenAI-side workaround for device/driver-specific DML accuracy issues;
the corresponding ONNX Runtime investigation is tracked in
[microsoft/onnxruntime#29739](https://github.com/microsoft/onnxruntime/issues/29739).

### C API

```c
OgaModel* model = NULL;

// Auto-detect.
OgaCheckResult(OgaCreateModel("./my-model.ortpackage", &model));

// Multi-EP package: create a config with an explicit ep, then the model from it.
OgaConfig* config = NULL;
OgaCheckResult(OgaCreateConfigFromPackageEp("./my-model.ortpackage", "openvino", &config));
OgaCheckResult(OgaCreateModelFromConfig(config, &model));
OgaDestroyConfig(config);
```

`OgaCreateModel` and `OgaCreateConfig` continue to work on flat directories unchanged.
When passed a package they auto-detect the execution provider; an ambiguous package
returns an error pointing at `OgaCreateConfigFromPackageEp`. The `FromPackageEp` entry
point rejects flat directories.

A directory is treated as a package when it has a top-level `manifest.json` and no
top-level `genai_config.json`. A flat model directory always keeps `genai_config.json` at
its root, so one that happens to carry an unrelated `manifest.json` is still loaded as a
flat directory.

Combining a model package with `OgaRuntimeSettings` is not supported and returns an
error. Runtime settings work as before with flat directories via
`OgaCreateModelWithRuntimeSettings`.

### C++ wrapper

```cpp
auto model = OgaModel::Create("./my-model.ortpackage");                                // auto-detect

// Multi-EP package: two-step load.
auto config = OgaConfig::CreateFromPackageEp("./my-model.ortpackage", "openvino");
auto model_ov = OgaModel::Create(*config);
```

`OgaConfig::CreateFromPackageEp` requires the path to be a model package.

## Runtime profiles

The selected variant's `genai_config.json` may contain typed runtime profiles for CUDA devices.
Base `engine.dynamic_batching` values must remain safe for the minimum supported device;
profiles are optional tuning upgrades applied once during Model creation, after provider/device
resolution and before Engine allocation.

Memory profiles currently require visible CUDA device 0, both as the current device and in
the provider options. Explicit `hardware_device_id` filtering is not supported with profiles.
To select a different physical GPU, set `CUDA_VISIBLE_DEVICES` before starting the process;
that GPU becomes visible ordinal 0. This restriction prevents selecting a profile using one
GPU's memory while loading its graph on another GPU.

```json
{
  "engine": {
    "dynamic_batching": {
      "num_blocks": 512,
      "max_batch_size": 8,
      "max_scheduled_tokens": 2048
    }
  },
  "runtime_profiles": [
    {
      "id": "24gib-to-32gib",
      "eligibility": {
        "minimum_total_device_memory_bytes": 25769803776,
        "maximum_total_device_memory_bytes": 34359738368,
        "minimum_free_device_memory_bytes": 8589934592,
        "maximum_free_device_memory_bytes": 21474836480
      },
      "overlay": {
        "model": {
          "decoder": {
            "filename": "model_32gib.onnx"
          }
        },
        "engine": {
          "dynamic_batching": {
            "num_blocks": 768,
            "max_batch_size": 12,
            "max_scheduled_tokens": 3072
          }
        },
        "search": {
          "chunk_size": 512
        },
        "speculative": {
          "max_draft_tokens": 6
        }
      }
    }
  ]
}
```

Profile IDs must be non-empty and unique. Every profile requires a minimum total-memory value
(`0` is valid); `maximum_total_device_memory_bytes` is optional and inclusive. Optional
`minimum_free_device_memory_bytes` and `maximum_free_device_memory_bytes` set inclusive bounds
on CUDA-reported free device memory; either bound may be omitted. The optional
`eligibility.is_integrated` boolean matches a GPU integrated with host memory when true, or a
discrete GPU when false. Omitting it matches either. Eligibility fields are combined with AND;
future typed conditions extend the same object. Profiles may share a total-memory range when
their free-memory ranges or explicit integrated/discrete conditions cannot match the same device.
Free memory cannot exceed total memory, so a free-memory minimum above the total-memory maximum
is invalid. A profile with no free-memory bounds or integrated condition matches either value
and must not overlap another reachable profile. No match uses the base settings. For example,
two profiles may share the same memory range with
`"eligibility":{"minimum_total_device_memory_bytes":0,"is_integrated":true}` and
`"eligibility":{"minimum_total_device_memory_bytes":0,"is_integrated":false}`.

Optional `minimum_effective_host_memory_bytes` and `maximum_effective_host_memory_bytes` set inclusive
bounds on the effective host memory, and optional `minimum_available_host_memory_bytes` sets a lower
bound on the host memory that is available now. The effective host memory is the physical memory, capped
by the Linux cgroup v2 `memory.max` limit that applies to the process. The available host memory is
`MemAvailable` from `/proc/meminfo` on Linux and the available physical memory reported by
`GlobalMemoryStatusEx` on Windows, capped by the cgroup headroom (`memory.max` minus `memory.current`) and
never above the effective host memory. The cgroup headroom only tightens an available memory that was read:
when `MemAvailable` cannot be read, the available host memory is unknown. The cgroup headroom counts page
cache charged to the cgroup as used, so it under-reports rather than over-reports. Within one profile, a
`maximum_effective_host_memory_bytes` below its own `minimum_effective_host_memory_bytes` or
`minimum_available_host_memory_bytes` is invalid, since the profile could never match.

On Linux the cgroup limit and headroom come from the process's own cgroup, not from the root of the
mounted cgroup hierarchy. The cgroup is the `0::<path>` entry of `/proc/self/cgroup`, located under the
cgroup2 mount in `/proc/self/mountinfo`. The mount may be rooted at a sub-cgroup, as in a container that
sees only its own cgroup, in which case the path is taken relative to the mount root. The limit is the
tightest `memory.max` and the headroom is the tightest `memory.max` minus `memory.current` over that
cgroup and each ancestor up to the mount root, so a service cgroup with a tighter limit or less headroom
than the process's own cgroup is honored. A level whose `memory.max` is `max`, or that has no `memory.max`
(the hierarchy root, or a cgroup without the memory controller), does not bound the process, while a
`memory.max` of `0` is a limit of zero bytes. cgroup v1 limits are not consulted, and a system without a
cgroup2 mount uses the physical memory unchanged. When cgroup v2 applies but the process's cgroup cannot be
read or located (an unreadable or malformed `/proc/self/cgroup` or `/proc/self/mountinfo`, a cgroup that is
not below any cgroup2 mount root, a `memory.max` that exists but cannot be read at any level, including the
root of a container's cgroup namespace, which looks like the hierarchy root but has the file, or an
unparseable `memory.max` or `memory.current`), both host memory facts are unknown rather than falling back to
the host-wide values.

A value the platform cannot report (for example the available host memory on macOS) or that could not be
resolved does not match a profile that bounds it. Because the available host memory never exceeds the
effective host memory, a `minimum_available_host_memory_bytes` above another profile's
`maximum_effective_host_memory_bytes` keeps the two profiles from overlapping.
`overlay` is typed and may contain any subset of these fields:

- `model.decoder.filename`
- `model.embedding.filename`
- `model.dflash2.filename`

  Embedding and DFlash2 filename overrides select matching graphs when a decoder
  variant changes activation precision. Their other base configuration fields,
  including shared initializers and tensor bindings, remain unchanged. Filenames
  must be non-empty package-relative paths; these overrides do not disable components.
- `model.decoder.session_options`: an object of string-valued ORT session config entries (for example
  `"session.moe.offload.mode": "required"`) that replace or add to the entries of the same name in
  the base `model.decoder.session_options`. A path-valued entry is resolved the same way as in the base
  `session_options`. The typed session options (for example `intra_op_num_threads` or
  `graph_optimization_level`) are rejected here.
- `engine.dynamic_batching.num_blocks`
- `engine.dynamic_batching.max_batch_size`
- `engine.dynamic_batching.max_scheduled_tokens`
- `engine.dynamic_batching.dflash2_max_snapshots`
- `search.chunk_size`
- `speculative.max_draft_tokens`

`dflash2_max_snapshots` defaults to `1`, accepts integers from `0` through
`2147483647`, and uses `0` to disable windowed DFlash 2 prefix snapshots without
disabling target prefix caching. The effective count is limited by the shared
cache memory budget and target fixed-state checkpoint capacity (`max_batch_size`);
it is not a guaranteed allocation. The selected runtime profile overrides the
base configuration, including an explicit `0` opt-out. The Engine uses the
resolved GenAI configuration when allocating its snapshot pool.
See [Engine prefix caching](paged_attention_engine.md)
for snapshot capture, lease protection, and replacement behavior.

Omitted fields retain their base values. Every other config field is rejected from a runtime
profile overlay. In particular, profiles cannot override `search.max_length`; applications set
request/session policy independently. Alternate decoder graphs may share one external-data file;
each graph still owns its graph-specific inputs, outputs, attributes, and small initializers.

The base `search.max_length` remains the default Engine Request length. The Engine's
`max_request_length` capability reports the hard per-request limit derived from the resolved target
cache and model context. A caller may explicitly choose a `max_session_tokens` value above the
default but not above that capability when it is nonzero. A zero capability means the cache-backed
ceiling is unavailable and preserves the `search.max_length` default and ceiling.

Selection uses CUDA-reported total and free device memory from the primary CUDA interface selected
by the normal provider append path, and queries integrated status only if a profile requires it.
If that capability cannot be queried, the base settings are used with a warning; existing
memory-only profiles do not need the new query. Device ordinal selection remains restricted to
visible CUDA device 0. Free device memory is sampled once during Model creation, before Engine
allocation; it may change after selection and does not represent free OS memory on a shared
CPU/GPU memory pool. `is_integrated` identifies memory topology, not safe capacity. Authors must
choose conservative blocks and verify peak OS-memory headroom on the target hardware. Actual
model and Engine allocation remains the authoritative fit check, not the free-memory threshold.
When GenAI logging is enabled, Model creation reports the chosen profile (or base configuration)
and the total/free device memory and integrated status used for selection. An unknown free-memory
value does not match a profile with free-memory bounds.

Setting `ORTGENAI_ENABLE_RUNTIME_PROFILE=<id>` applies the profile with that `id` and skips
eligibility matching, so the profile of a smaller GPU can be tried on a larger one. An id that is
not in `runtime_profiles` fails Model creation instead of falling back to the base settings; an
empty value is ignored. The value `none` selects the base settings and skips every profile, unless a
profile is actually named `none`, in which case that profile is applied like any other id. The override only takes effect for models that declare `runtime_profiles`.
The forced profile's overlay is applied as written, even if the device is too small for it, and the
integrated-status query is skipped, so a device that cannot report it does not drop the forced profile.

## Authoring notes

- Every variant declared in the component's `variants` map must have its own directory
  containing a `genai_config.json`. Variant directories are completely independent — they
  may differ in any genai_config field, including `context_length`, tokenizer-related
  defaults, or the set of ONNX graphs they load.
- Variants targeting the same execution provider must each declare a distinct
  `compatibility_string` (and typically a `device`) so the EP can score them against the
  local hardware. ONNX Runtime treats the string as opaque and forwards it to the EP's
  validator; the EP defines the syntax.
- Files shared across variants live in a content-addressed shared asset under
  `shared_assets/sha256-<hex>/`. Reference them from `genai_config.json` with the `sha256:`
  scheme so multiple variants share a single on-disk copy.
- The model package's execution provider names must match what ONNX Runtime expects
  (`CPUExecutionProvider`, `CUDAExecutionProvider`, `DmlExecutionProvider`,
  `OpenVINOExecutionProvider`, ...). The short forms used by genai_config (`cuda`, `dml`,
  `openvino`, ...) are not accepted by ORT in this position.
