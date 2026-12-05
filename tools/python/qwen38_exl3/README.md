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
(including `dflash2.onnx`/`dflash2.onnx.data` unless `--target-only` is used).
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
python -m unittest -v test_build_package_exl3
```

ORT's `test_trellis_packed_ops.py` additionally tests native CPU/CUDA gathers and
FP16/BF16 decode/prefill against an independent bit-by-bit EXL3 ring decoder.
