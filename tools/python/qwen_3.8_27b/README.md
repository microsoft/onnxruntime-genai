# Native EXL3 Qwen3.8-27B ONNX export

`build_package_exl3.py` replaces **all** target weights in a compatible
Qwen3.8-27B ONNX graph template (either an existing EXL3 Qwen3.8-27B package or
a legacy banded-LM-head package) with tensors from an EXL3 safetensors checkpoint.
The template contributes topology and runtime configuration, not target weights.
Its optional INT4 DFlash2 drafter is retained, with the EXL3 target LM head shared
between target and drafter.

```powershell
$env:ORTGENAI_GPU_EMBEDDING = "0"
python .\build_package_exl3.py `
  --model <exl3-checkpoint-dir> `
  --template-dir <qwen38-template-package> `
  --output <output-package-dir> `
  --cpu-embed
```

The template must be a compatible Qwen3.8-27B ONNX package with GPU inline embedding
(including `dflash2.onnx`/`dflash2.onnx.data` unless `--target-only` is used); see
[Template requirements](#template-requirements).
Use the 4bpw checkpoint for a 4bpw package. `--target-only` omits DFlash2.
Output directories must not already exist; the package is built in
`<output>.partial` and renamed only after ONNX validation succeeds. The staging
directory must not overlap the checkpoint or template. `tokenizer.json` and
`tokenizer_config.json` are required; standalone chat templates and generation
defaults are copied when present.
`--num-blocks N` replaces the KV block count of the default engine and every
per-GPU runtime profile; by default the template's tiers are kept.
`--cpu-embed` exports a standalone CPU
`embedding.onnx`, removing the 2.37 GiB dense BF16 embedding from GPU memory for
both target and drafter. BF16 KV and the template's chunk-size profile are retained.
Set `ORTGENAI_GPU_EMBEDDING=0` when running these packages to force CPU placement:
GenAI otherwise may automatically promote the standalone embedding to GPU if
sufficient VRAM headroom remains. Record this setting in benchmark comparisons.

Requires an ORT CUDA build with `onnxruntime_USE_TRELLIS=ON` and native EXL3 IDs
`111..118`, `122` (2.5 bpw), and `123` (3.5 bpw). Only the fixed 64-layer
Qwen3.8-27B text architecture and the native `mul1` codebook are supported.
Vision and native MTP tensors in the checkpoint are not included in the ONNX graph.

## Template requirements

The exporter rewrites packed nodes in place, so the template graph must already use packed operators:

- every dense projection is a `com.microsoft::MatMulPacked` node whose weight is named `blk.<N>.<proj>.weight`
  (GGUF naming) or `model.language_model.layers.<N>.<proj>.trellis` / `.weight` (HF naming);
- the LM head under `/lm_head/` is either one `MatMulPacked` node or `MatMulPacked` vocabulary bands
  (`/lm_head/bandNN/MatMulPacked`) sharing one input and reassembled by a final `Gather`;
- the token embedding is an inline `GatherPacked` node (the CPU `embedding.onnx` is produced by `--cpu-embed`);
- for combined exports, `genai_config.json` has a `model.dflash2` section and the package has `dflash2.onnx` and
  `dflash2.onnx.data`, whose LM head is also `MatMulPacked`.

Supported templates are:

1. A package produced by this script. It has a single `/lm_head/MatMulPacked` LM head and HF tensor names, so an
   existing EXL3 package can be the `--template-dir` for another EXL3 checkpoint (for example a different bitrate):

   ```powershell
   python .\build_package_exl3.py --model <other-exl3-checkpoint-dir> `
     --template-dir <existing-qwen38-exl3-package> --output <new-output-package-dir>
   ```

2. A Qwen3.8-27B NariQ package with GGUF-named `MatMulPacked` projections and a banded `MatMulPacked` LM head
   (optionally with fused `TrellisSwiGLURht` MLPs). Its weights are not retained.

Packages from the shared model builder (`src/python/py/models/builder.py`), including the standard BF16 or INT4
DFlash2 packages, use `MatMul`/`MatMulNBits` projections and LM head and are therefore not supported templates.
The exporter rejects such a template with an error that points to this section. This repository has no
command that builds a first template from a Hugging Face checkpoint; start from one of the packages above.

## Native EXL3 format and ORT backend

| Property | Native EXL3 (`mul1`) |
|---|---|
| Tiles and ring | 16x16, tail-biting 16-bit windows in tensor-core fragment order |
| Tile array order | `(K/16, N/16, 16*bits)` (input-tile-major) |
| Codebook | `x = s * 0x83DCD12D`, sum four unsigned bytes, FP16 FMA (`0x1EEE`, `0xC931`) |
| Rates | Integer 1..8 (`111..118`) plus 2.5 (`122`) and 3.5 (`123`) |
| Scales | `suh`/`svh` converted FP16 → FP32 (no `s16`) |
| Rotations | Normalized Sylvester 128-point Hadamard on both sides |
| Embedding in these checkpoints | Dense BF16 |

The ORT CUDA EP decodes native EXL3 fragments in registers directly onto
tensor-core MMA fragments (decode GEMV for `M <= 32`, grouped GEMV for shared
inputs, and fused prefill GEMM with SM89/SM120 FP16-accumulate tiling for `M > 32`).
No requantization or persistent dense weight cache is used. Sign/scale vectors
are converted from FP16 to FP32, exactly preserving their represented values.
HF RMSNorm weights receive the required +1 offset; GDN weights remain in HF head
order rather than applying the GGUF V-head permutation.

The package copies compressed safetensors shards unchanged and references their
tensor offsets. Independent copies (rather than hard links) satisfy the ONNX
external-data checker's hardlink protection. Shards may include unused vision/MTP
bytes on disk; only referenced text tensors occupy GPU memory.

`exl3_export.json` records source metadata, per-projection rates, CPU embedding
mode, and runtime settings. ONNX validation registers ORT's documented
standard-domain `SimplifiedLayerNormalization` schema; external-data safety
checks are not disabled.

## Tests

```powershell
python -m unittest -v test_qwen38_exl3_export
```

ORT's `test_trellis_packed_ops.py` additionally tests native CPU/CUDA gathers and
FP16/BF16 decode/prefill against an independent bit-by-bit EXL3 ring decoder.
