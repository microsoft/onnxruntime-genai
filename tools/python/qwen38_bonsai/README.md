# PrismML Ternary Bonsai 2.5 27B (`PTQ1_0`) ONNX Export

`build_package_bonsai_gguf.py` exports `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (`PTQ1_0` and `PTQ1_0-mtp`)
to an ONNX Runtime GenAI package (`model.type = "qwen3_5_text"`) using:

- `com.microsoft::GatherPacked` (`packed_type = 143` `PTQ1_0`) + `com.microsoft::FastWalshHadamard` (`post_scale = signs_5120`, `block_size = 1024`) for the Hadamard-latent token embedding table (`token_embd.weight`).
- `com.microsoft::MatMulPacked` (`packed_type = 143` `PTQ1_0`) for all 64 trunk layers' ternary projections and `output.weight`, pointing zero-copy into the `.gguf` file. The input Hadamard is folded into each projection (`input_hadamard_block_size = 1024`, input 5 `input_hadamard_signs = signs_K`), which the CUDA PTQ1_0 kernels apply inside their INT8 activation quantization with results identical to a separate `com.microsoft::FastWalshHadamard` node. Pass `--no-fuse-hadamard` to export the separate shared `FastWalshHadamard` (`pre_scale = signs_K`, `block_size = 1024`) nodes instead, e.g. for an ONNX Runtime build whose `MatMulPacked` predates `input_hadamard_block_size`.
- Optional 1-layer self-speculative `mtp.onnx` (`packed_type = 2` `Q4_0` projections + shared `token_embd.weight` and `output.weight`) when exporting `-mtp.gguf`.

## Usage

```powershell
# Base PTQ1_0 target package (synthesizes tokenizer.json from GGUF metadata automatically):
python .\build_package_bonsai_gguf.py `
  --gguf D:\git\Ternary-Bonsai-2.5-27B-GGUF\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf `
  --output D:\models\Ternary-Bonsai-2.5-27B-PTQ1_0-ONNX

# MTP variant (builds both model.onnx and mtp.onnx):
python .\build_package_bonsai_gguf.py `
  --gguf D:\git\Ternary-Bonsai-2.5-27B-GGUF\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf `
  --output D:\models\Ternary-Bonsai-2.5-27B-PTQ1_0-MTP-ONNX
```

The output directory and its `.partial` staging directory must not overlap the
input GGUF file or tokenizer directory. The packaged checkpoint is always named
`weights.gguf` to keep it separate from generated graphs and sidecars.

## Relationship to the shared model builder

Like the other packaging tools under `tools/python`, this exporter builds its graphs
directly instead of inheriting the shared `Model` infrastructure in
`src/python/py/models` (see `DESIGN.md`). The shared builder cannot express this
package yet: its GGUF loader (`loaders/gguf.py`) only reads float16/float32 GGUF tensors and has
no `PTQ1_0` (type 143) support, `Model` has no `MatMulPacked`/`GatherPacked`/
`FastWalshHadamard` emitters or Prism Hadamard folding, and its serialization writes
its own external data rather than referencing tensors zero-copy inside the `.gguf`
file. Consequently, fixes to the shared Qwen3.5 attention, recurrent-state, MTP, and
serialization code do not reach this exporter automatically and must be mirrored here.
Moving GGUF/`PTQ1_0` parsing into a loader and the packed projections and Hadamard
transforms into the shared builders is tracked in
[#3080](https://github.com/microsoft/onnxruntime-genai/issues/3080).

## Unit tests

```powershell
python -m unittest -v test_build_package_bonsai_gguf
```
