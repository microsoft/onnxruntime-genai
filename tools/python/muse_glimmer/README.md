# Muse Glimmer 1.5 30B: ONNX Runtime GenAI package tools

Export, quantization, calibration and validation tools for an ONNX Runtime GenAI package of the text model of
[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), optionally with its
DFlash 2 block drafter [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
for speculative decoding. The packages target NVIDIA GPUs with the CUDA plugin execution provider and run on the GenAI
`Engine` with CUDA graphs.

## Package design

- Decoder: 52 layers (13 global NoPE layers, 39 sliding-window layers with RoPE and a 2048-token window), 32 query /
  2 KV heads of 128, a sigmoid output gate and RMS norms on both sides of every sublayer.
- Every projection is a `MatMulNBits` with weights prepacked in the CUDA SM80 fpA_intB layout (`weight_prepacked=1`):
  INT4 symmetric block-32 GPTQ codes for the decoder (q/k/v and the output gate share one projection, as do the MLP
  gate and up projections), and INT8 for the LM head (FP16 activations and scales).
- `SandwichNorm` fuses each post-sublayer norm, the residual add and the next pre-sublayer norm, with FP32 `1 + w`
  scales.
- `PagedAttention` applies the QK norms and RoPE, reads the output gate in place from the packed projection
  (`output_gate_packed`) and keeps an INT8 KV cache with calibrated per-channel scales.
- The embedding is a separate model (`embedding.onnx`) over the RMS-normalized BF16 table that runs on the CPU or the
  GPU.
- With `--dflash2`, the decoder also returns `aux_hidden_states` (the residual stream after the drafter's
  `target_layer_ids` layers) and the package gets `dflash2.onnx`. The drafter's projections are INT4 with MSE-searched
  scales; it shares the decoder's INT8 LM head through `shared_initializers` and un-normalizes the shared embeddings
  with a per-token RMS table. `genai_config.json` gets the `model.dflash2` section, and `num_blocks` grows by the
  blocks GenAI reserves for the drafter's window ring.

The operators require an ONNX Runtime build with `SandwichNorm`, the `PagedAttention` output gate
(`output_gate` without relative attention and `output_gate_packed`) and, for fast speculative verification on SM90,
the group-16 speculative XQA kernel and the INT4 tensor-core GEMV.

## Files

| File | Purpose |
|---|---|
| `build_package.py` | Builds a package from the checkpoint: decoder, embedding, tokenizer files and `genai_config.json` (`--config-only` rewrites the config from `build_recipe.json`; `--dflash2` adds the drafter) |
| `build_dflash2.py` | Exports the DFlash 2 drafter (`dflash2.onnx`) into a package built with its `aux_layers` |
| `quant_utils.py` | Block-wise INT4 / INT8 quantization with the `MatMulNBits` encoding, MSE scale search and SM80 prepacking |
| `gptq.py` | Sequential GPTQ INT4 codes per layer group, calibrated on prose, code and model-written replies |
| `kv_calibrate.py` | Per-channel INT8 KV cache scales from model-written replies |
| `pytorch_ref.py` | Hugging Face reference model with per-linear fake quantization and KLD helpers |
| `kld.py` | KLD reference corpus (prose, code and model-written reasoning replies) and package evaluation |
| `sweep.py` | Per-group and per-layer precision sweeps on the PyTorch reference |
| `parity.py` | Logit parity of a (possibly `--max-layers` truncated) package against the reference with the same weights |
| `ort_runner.py` | Runs a package's decoder directly with ONNX Runtime, mirroring the Engine's paged bindings |
| `genai_tools.py` | Engine helpers: smoke test, single-request benchmark (with speculative statistics) and calibration traces |
| `dflash2_ref.py` | PyTorch reference of the drafter and offline acceptance on reasoning traces |
| `dflash2_parity.py` | Drafter parity: ONNX candidates and accepted lengths against the PyTorch reference |

## Workflow

```bash
M=/data/models/Muse-Glimmer-1.5-30B; W=<work dir>
# Calibration traces (written by an INT8 package) and GPTQ codes
python genai_tools.py traces --model <int8 package> --out $W/traces.jsonl --n 256 \
    --lcb-prepare <dir with prepare_lcb.py> --lcb-evaluated <evaluated LCB jsonl> --mmlu <MMLU-Pro sample jsonl>
python gptq.py --out $W/gptq_int4 --seqs 256 --traces $W/traces.jsonl --trace-frac 0.667
# KV scales (from a BF16-KV package)
python kv_calibrate.py --onnx <bf16-kv package> --traces $W/traces.jsonl --out $W/kv_scales.json
# Package, optionally with the drafter
python build_package.py --out <package> --recipe '{"int4_weights": "'$W'/gptq_int4", "kv_cache": "int8", "kv_scales": "'$W'/kv_scales.json"}' \
    [--dflash2 /data/models/Muse-Glimmer-1.5-30B-assistant]
# Validation
python kld.py eval --onnx <package> --ref <kld reference dir>
python parity.py --onnx <package built with --max-layers 4>
python dflash2_parity.py --package <package with dflash2>
python genai_tools.py bench --model <package> [--prompt-tokens 32768]
```

`genai_tools.py` and the Engine helpers must import ONNX Runtime GenAI before `torch` / `transformers`; the CUDA
libraries bundled with those clash with the plugin's otherwise. Environment variables:

- `GLIMMER_EP_LIB`: the CUDA plugin EP library (default: the one in the installed `onnxruntime` package).
- `GLIMMER_GENAI_WHEEL`: an ONNX Runtime GenAI build's wheel directory, imported instead of the installed package.
- `GLIMMER_GENAI_LOG=1`: GenAI warnings and graph-capture logging.

## Results (H200, INT4 GPTQ + INT8 KV package)

| Package | KLD | MMLU-Pro 200 | LiveCodeBench v6 | Decode tok/s | SPEED-Bench c1 geomean | Peak VRAM, 256K request |
|---|---|---|---|---|---|---|
| Target only | 0.0153 | 85.5% | 91.4% | 151 | 116 tok/s | 21.8 GiB (CPU embedding) / 24.4 GiB (GPU) |
| Target + DFlash 2 | same target | 84.5% | 89.7% | 390 - 501 on reasoning | 228 tok/s | 25.3 GiB under a 30 GiB limit |

Quality differences between the two rows are within the sampling error of the benchmarks; speculative decoding keeps
the target's distribution.
