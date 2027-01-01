# Muse Glimmer 1.5 30B: ONNX Runtime GenAI package tools

Export, quantization, calibration and validation tools for an ONNX Runtime GenAI package of the text model of
[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), optionally with its
DFlash 2 block drafter [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
for speculative decoding. The packages target NVIDIA GPUs with the CUDA plugin execution provider and run on the GenAI
`Engine` with CUDA graphs.

## Package design

- Decoder: 52 layers (13 global NoPE layers, 39 sliding-window layers with RoPE and a 2048-token window), 32 query /
  2 KV heads of 128, a sigmoid output gate and RMS norms on both sides of every sublayer.
- From the BF16 checkpoint, every projection is a `MatMulNBits` with weights prepacked in the CUDA SM80 fpA_intB layout (`weight_prepacked=1`):
  INT4 symmetric block-32 GPTQ codes for the decoder (q/k/v and the output gate share one projection, as do the MLP
  gate and up projections), and an INT4 GPTQ LM head (`lm_head_gptq.py`; FP16 activations and scales; `"lm_head": 8`
  keeps an RTN INT8 head).
- INT4 scales keep six (BF16) or nine (FP16) significant bits (`quant_utils.short_scales`), so that the CUDA tensor-core
  GEMV dequantizes with one FMA instead of two operations. The KLD does not change; `build_ubtree_package.py` rounds the
  scales of an older source package in a copy of its weights.
- With `fused_swiglu`, each MLP gate/up projection applies the SwiGLU itself (`MatMulNBits` `activation="swiglu"`,
  gate and up rows interleaved in blocks of 4), which saves a kernel per layer and step.
- `"nvfp4_weights"` in the recipe replaces the INT4 weights of the decoder and the LM head by NVFP4 ones
  (`MatMulBlockQuantizedFp4Weight`, blocks of 16), from a directory with `layer_<i>.safetensors` and `lm_head.safetensors`
  in the layout of the official NVFP4 checkpoint. Both formats read 4.5 bits per weight. The BF16 projections are stored in
  the order of `weight_prepacked=1`, which the decode kernel unpacks fastest.
- `SandwichNorm` fuses each post-sublayer norm, the residual add and the next pre-sublayer norm, with FP32 `1 + w`
  scales.
- `PagedAttention` applies the QK norms and RoPE, reads the output gate in place from the packed projection
  (`output_gate_packed`) and keeps an INT8 KV cache with calibrated per-channel scales. `"kv_cache_global": "int4"`
  instead keeps a packed per-channel INT4 cache for the 13 global layers (half their KV memory, 0.87 GiB less at 256K,
  at about +0.008 KLD; see below).
- From Meta's NVFP4 checkpoint
  ([Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)), every projection and the
  LM head is a `MatMulBlockQuantizedFp4Weight` and the embedding a `GatherBlockQuantized`, with the codes and scales of the
  checkpoint bit for bit. See [NVFP4 packages](#nvfp4-packages).
- The embedding is a separate model (`embedding.onnx`) over the RMS-normalized BF16 table that runs on the CPU or the
  GPU.
- With `--dflash2`, the decoder also returns `aux_hidden_states` (the residual stream after the drafter's
  `target_layer_ids` layers) and the package gets `dflash2.onnx`. The drafter's projections are INT4 with MSE-searched
  scales; it shares the decoder's LM head through `shared_initializers` and un-normalizes the shared embeddings
  with a per-token RMS table. `genai_config.json` gets the `model.dflash2` section, and `num_blocks` grows by the
  blocks GenAI reserves for the drafter's window ring.
- With `"tree": true`, every `PagedAttention` also takes `tree_parent_ids` (input 23), and the Engine verifies a draft
  tree each step instead of a chain (GenAI UBTree tree verification): the 15 best nodes of the drafter's candidate
  lattice, in the chain's 16 verify rows. A UBTree drafter (a checkpoint with `dflash_config.bigram_selector`, such as
  Muse-Glimmer-1.5-30B-UBTree) keeps the DFlash 2 backbone with its own candidate selector, trained for trees, and is
  exported as `ubtree.onnx` with its trained tree settings. `build_ubtree_package.py` derives either tree package from
  a `--dflash2` package: only `model.onnx`'s graph and `genai_config.json` change (and the INT4 scales of a source
  without short ones), plus `ubtree.onnx` for the UBTree drafter. A tree of N nodes needs N + 1 verify rows, so both
  builders reject one that does not fit in `--max-verify-rows` (default 16).
- Trees also draft copies (`copy_min_match`): where the last 12 tokens of a request occurred before, the tokens that
  followed them take a branch of the tree, or all of it once such copies held. A file rewritten with an edit then advances
  by up to a whole tree per step.
- With `"fused_drafter": true`, `ubtree.onnx` uses `ShiftMixTransition` (block output, residual, norm and the grouped
  dynamic convolution between two sublayers) and `DraftCandidateScores` (top-k and transition scores), about 40 kernels
  fewer per step. Its cached context is bit-identical to that of the unfused graph.

The operators require an ONNX Runtime build with `SandwichNorm`, the `PagedAttention` output gate
(`output_gate` without relative attention and `output_gate_packed`), `MatMulNBits` `activation="swiglu"` (for
`fused_swiglu`) and, for fast decode and 16-row speculative verification on SM90, the split-KV GQA decode kernel and
the INT4 tensor-core GEMV. By default the Engine verifies up to 15 drafts per step (16 rows through the target, over all
requests).

## Files

| File | Purpose |
|---|---|
| `build_package.py` | Builds a package from the checkpoint: decoder, embedding, tokenizer files and `genai_config.json` (`--config-only` rewrites only the config, see below; `--dflash2` adds the drafter) |
| `build_dflash2.py` | Exports the DFlash 2 drafter (`dflash2.onnx`), or a UBTree drafter (`ubtree.onnx`), into a package built with its `aux_layers` |
| `build_ubtree_package.py` | Derives a draft-tree package from a `--dflash2` package: `tree_parent_ids` in `model.onnx`, the tree settings in `genai_config.json` and, with `--drafter`, a UBTree drafter (otherwise it keeps the source's drafter); the other files are hard-linked, unless the INT4 scales need rounding |
| `build_scratch_drafter.py` | Puts a UBTree drafter that was trained from random weights (`MuseScratchDraftModel`: narrow layers, some of which read the target's KV cache, and an LM head for part of the vocabulary) into a tree package, INT4 or NVFP4 |
| `onnx_graph.py` | ONNX graph, external-data and checkpoint helpers shared by the builders |
| `quant_utils.py` | Block-wise INT4 / INT8 quantization with the `MatMulNBits` encoding, short INT4 scales, MSE scale search, SM80 prepacking and the prepacked order of NVFP4 codes |
| `gptq.py` | Sequential GPTQ INT4 codes per layer group, calibrated on prose, code and model-written replies |
| `fp4_input_calibrate.py` | Input scales of the attention projections of an NVFP4 package (`attention_input_scales`) |
| `kv_calibrate.py` | Per-channel INT8 (or, with `--qmax 7 --layers global`, INT4) KV cache scales from model-written replies |
| `lm_head_gptq.py` | GPTQ INT4 codes of the LM head from the Hessian of its FP16 input (`lm_head_codes`) |
| `pytorch_ref.py` | Hugging Face reference model with per-linear fake quantization and KLD helpers |
| `kld.py` | KLD reference corpus (prose, code and model-written reasoning replies) and package evaluation, also after long prompts |
| `sweep.py` | Per-group and per-layer precision sweeps on the PyTorch reference |
| `package_weights.py` | Reads the codes and scales of a package's graphs back as Hugging Face weights, for the parity scripts |
| `parity.py` | Logit parity of a (possibly `--max-layers` truncated) package with the Hugging Face model on the package's own weights, LM head type and KV cache rounding; `--checkpoint` compares with the BF16 checkpoint instead |
| `ort_runner.py` | Runs a package's decoder directly with ONNX Runtime, mirroring the Engine's paged bindings |
| `genai_tools.py` | Engine helpers: smoke test, single-request benchmark (with speculative statistics) and calibration traces |
| `dflash2_ref.py` | PyTorch reference of the drafter and offline acceptance on reasoning traces |
| `dflash2_parity.py` | Drafter parity: ONNX candidates and accepted lengths against the PyTorch reference with the package's weights |

## Workflow

```bash
M=/data/models/Muse-Glimmer-1.5-30B; W=<work dir>
# Calibration traces (written by an INT8 package) and GPTQ codes
python genai_tools.py traces --model <int8 package> --out $W/traces.jsonl --n 256 \
    --lcb-prepare <dir with prepare_lcb.py> --lcb-evaluated <evaluated LCB jsonl> --mmlu <MMLU-Pro sample jsonl>
python gptq.py --out $W/gptq_int4 --seqs 256 --traces $W/traces.jsonl --trace-frac 0.667
# KV scales (from a BF16-KV package)
python kv_calibrate.py --onnx <bf16-kv package> --traces $W/traces.jsonl --out $W/kv_scales.json
# GPTQ INT4 LM head
python lm_head_gptq.py --out $W/lm_head_gptq.safetensors --traces $W/traces.jsonl [--eval]
# Package, optionally with the drafter
python build_package.py --out <package> --recipe '{"int4_weights": "'$W'/gptq_int4", "kv_cache": "int8",
    "kv_scales": "'$W'/kv_scales.json", "fused_swiglu": true, "lm_head": 4,
    "lm_head_codes": "'$W'/lm_head_gptq.safetensors"}' [--dflash2 /data/models/Muse-Glimmer-1.5-30B-assistant]
# Optional INT4 KV for the global layers: kv_calibrate.py --qmax 7 --layers global --out $W/kv_scales_int4.json, then
#   "kv_cache_global": "int4", "kv_scales_global": "'$W'/kv_scales_int4.json" in the recipe
# Draft trees from a --dflash2 package (--source-recipe: its build_recipe.json if the package does not ship it)
python build_ubtree_package.py --source <dflash2 package> --out <tree package>
python build_ubtree_package.py --source <dflash2 package> --out <ubtree package> \
    --drafter /data/models/Muse-Glimmer-1.5-30B-UBTree
# A UBTree drafter trained from random weights; the package has to be built with the drafter's feature layers as "aux_layers"
python build_scratch_drafter.py --base <tree package> --drafter <checkpoint> --head-rows <checkpoint>/head_rows.npy \
    --out <package> --rounding qat [--config-from <package whose Engine settings to use>]
# 31 nodes in 32 verify rows, always the full tree
python build_ubtree_package.py --source <dflash2 package> --out <32-row package> \
    --tree-budget 31 --max-verify-rows 32 --adaptive-tree-budget 0
# NVFP4 package (see below)
python build_package.py --model <Muse-Glimmer-1.5-30B-NVFP4> --out <package> --dflash2 <UBTree drafter> --recipe '{
    "lm_head": 8, "kv_cache": "int8", "kv_scales": "'$W'/kv_scales.json", "fused_swiglu": true, "fused_drafter": true,
    "attention_input_scales": "'$W'/attention_input_scales.json", "quantized_prompts": true}'
# Other Engine settings for an existing package; every setting that is not named keeps its value
python build_package.py --out <package> --config-only --max-batch-size 4 --kv-requests 2
# Parity of the runtime: the package against PyTorch with the package's own weights
python parity.py --onnx <package, complete or built with --max-layers 4>
python dflash2_parity.py --package <package with dflash2.onnx>
# Quality of the quantization: the package against the BF16 checkpoint
python kld.py eval --onnx <package> --ref <kld reference dir>
# Speed of one request
python genai_tools.py bench --model <package> [--prompt-tokens 32768]
```

The builders record the Engine settings (`--max-batch-size`, `--kv-requests`, `--max-scheduled-tokens` and
`--max-verify-rows`) in `build_recipe.json`. `build_package.py --config-only` and `build_ubtree_package.py` start from the
settings of the package they are given, and from its paged block size; for a package whose recipe does not record them yet,
they read them from its `genai_config.json`.

`genai_tools.py` and the Engine helpers must import ONNX Runtime GenAI before `torch` / `transformers`; the CUDA
libraries bundled with those clash with the plugin's otherwise. Environment variables:

- `GLIMMER_EP_LIB`: the CUDA plugin EP library (default: the one in the installed `onnxruntime` package).
- `GLIMMER_GENAI_WHEEL`: an ONNX Runtime GenAI build's wheel directory, imported instead of the installed package.
- `GLIMMER_GENAI_LOG=1`: GenAI warnings and graph-capture logging.

### FP8 prefill on and off

The FP8 prefill is part of the `datacenter-gpu-120gb` runtime profile, and only prompt chunks of at least 512 rows use it.
`bench` and `kld.py eval` run with a package's base config unless `--profile` names one of its profiles, so by default they
measure the INT4 prefill. `--fp8-prefill on` / `off` sets the option whatever the package and the profile say; both commands
print the runtime profile, the session option and the prompt chunk of the run first, and `on` rejects a prompt that is too
short for the FP8 kernels.

```bash
# Time to first token, with the other settings of the large-GPU profile
python genai_tools.py bench --model <package> --profile datacenter-gpu-120gb --prompt-tokens 32768 --fp8-prefill on
python genai_tools.py bench --model <package> --profile datacenter-gpu-120gb --prompt-tokens 32768 --fp8-prefill off
# KLD of the prompt's rows
python kld.py eval --onnx <package> --ref <kld reference dir> --chunk 8192 --fp8-prefill on   # or off
# KLD after a 64K prompt: of its last rows, and of the 1,024 tokens after them in 16-row decode steps
python kld.py make-ref --out $W/kld_ref_64k --seq-len 65536 --score-last 4096 --only prose code
python kld.py eval --onnx <package> --ref $W/kld_ref_64k --chunk 8192 --decode-rows 1024 --fp8-prefill on   # or off
```

## NVFP4 packages

- **Weights:** Meta's NVFP4 codes, block scales and tensor scales, unchanged; q/k/v and the output gate share one
  projection, as do the MLP gate and up projections (rows interleaved for the fused SwiGLU).
- **Graph:** each MLP is one `GatedMlpBlockQuantizedFp4Weight`, whose two products run as a pipeline. `SandwichNorm` and
  `PagedAttention` also return their result in NVFP4 values, in the encoding that the product behind them multiplies with
  (`encoded_Y`, `encoded_output`), so that no kernel has to encode it.
- **Activations:** on SM 12.0, steps of 2 to 64 rows hold each activation in `"decode_terms"` NVFP4 values (default 2) and
  run on the FP4 tensor cores. KLD is 0.0495 with two and 0.0492 with three; two save 0.5 ms of a 14 ms step on RTX 5090.
  Single rows, the LM head up to 16 rows and other devices keep BF16 or FP16 activations.
- **Prompts** (`"quantized_prompts": true`, `ep.cuda.matmul_fp4_w4a4_prefill`): activations rounded to NVFP4, one term in
  the MLP, for which the release has calibrated input scales, and two in the attention. `fp4_input_calibrate.py` measures
  the attention's input scales on a package built without them. With one term in the attention, the time to the first
  token drops by another 8% and the KLD of replies does not change, but that of positions inside prompts rises from 0.082
  to 0.100. Their attention runs on the INT8 tensor cores (`ep.cuda.paged_attention_int8_prefill`, SM 12.0), which takes a
  quarter off a 100K-token prompt at the same KLD.
- **Tree:** 31 nodes, 15 from 16K tokens on. A 32-row step takes 1.06x the time of 16 rows.
- **KV scales:** `kv_calibrate.py` takes the largest value of every channel times 1.35. Scales at the 99.99th percentile,
  as before, clip: KLD 0.0549 against 0.0491, where a BF16 cache gives 0.0479 (a quarter of the reference suite below).

For an INT4 package, `"quantized_prompts": true` (`--quantized-prompts` of `build_ubtree_package.py`) puts INT8 activations
and INT8 attention for prompts and the full 15-node tree into the `consumer-gpu-32gb` runtime profile, which GenAI selects on GPUs with 30 to
36 GB. `--kv-scales` replaces the KV scales of the source package.

Both kinds need the ONNX Runtime and GenAI builds that these tools come with: `GatedMlpBlockQuantizedFp4Weight`,
`MatMulBlockQuantizedFp4Weight` with `activation`, `input_terms` and `terms`, the options above, and `copy_min_match` in
the Engine.

KLD against the BF16 model on `jesdga/basalt-quality-v2` (Muse Glimmer part, 315,754 scored rows; prompts in chunks, replies in
16-row steps): NVFP4 0.0495 with 93.02% top-1 agreement, INT4 0.0494 with 93.16%. Scored through the prompt path instead, the
NVFP4 package gives 0.0764 and 91.38%.

## Results (H200; INT4 GPTQ decoder and LM head, fused SwiGLU, INT8 KV)

| Package | KLD | MMLU-Pro 200 | LiveCodeBench v6 | Decode tok/s | SPEED-Bench c1 geomean output | Peak VRAM, 256K request |
|---|---|---|---|---|---|---|
| Target only | 0.0161 | 86.0% | - | 162 (151 after a 32K prompt) | 124.7 tok/s | 19.2 GiB (CPU embedding) / 21.8 GiB (GPU) |
| Target + DFlash 2, 16-row verification | same target | 85.0% | 90.9% | 417 - 655 on reasoning | 255 tok/s | 25.3 GiB under a 30 GiB limit |

The benchmark scores are one run each. Both rows run the same target, whose distribution speculative decoding keeps, so
their two MMLU-Pro questions of difference (172 and 170 of 200) do not rank the packages. The v1 recipe (INT8 LM head, no
fused SwiGLU) scored KLD 0.0153, MMLU-Pro 85.5% (171 of 200) and LiveCodeBench 91.4% (160 of 175 problems, against 159
for the package above), and decodes at 156 tok/s on the same runtime; with 8-row verification its drafter package
reached 228 tok/s on SPEED-Bench.

### Draft trees

SPEED-Bench v1.1 at concurrency 1 (greedy; geometric mean over the eight cells) on a newer runtime than the table above,
for packages derived from the same `--dflash2` package with `build_ubtree_package.py`:

| Drafting | Output tok/s | Per-request tok/s |
|---|---|---|
| DFlash 2 chain, adaptive 4 / 8 / 16 verify rows | 303.2 | 540.3 |
| DFlash 2 tree (`"tree": true`), adaptive 8 / 16 rows | 317.2 | 568.6 |
| UBTree drafter (`ubtree.onnx`, 32 candidates), adaptive 8 / 16 rows | 317.9 | 570.2 |
| UBTree drafter, the full 15-node tree every step | 303.7 | 535.9 |

- The UBTree drafter accepts more tokens per step than the DFlash 2 tree, but a round that verifies 16 rows costs about
  1.2x one of 8 rows. Its gain therefore comes from the adaptive choice between its full tree and its best 7 nodes.
- `"fp8_prefill": true` is opt-in: the option goes into the `datacenter-gpu-120gb` runtime profile of `genai_config.json`,
  and the base config keeps the INT4 prefill. GenAI selects that profile by itself on GPUs with at least 120 GB; with
  `ORTGENAI_ENABLE_RUNTIME_PROFILE=none`, or on smaller GPUs, prompts run on the INT4 kernels. As every package with a
  runtime profile, it runs on CUDA device 0 only (choose the GPU with `CUDA_VISIBLE_DEVICES`) unless the profiles are
  turned off with `none`. Its speed and its costs are below.
- Concurrent requests: the `max_verify_rows` / `max_drafting_requests` / `context_only_steps` limits also bound trees.
  DFlash 2 tree at 2 / 4 / 8 / 16 requests: 590 / 762 / 1,049 / 1,573 tok/s, against 553 / 723 / 859 / 895 when
  every request verifies its full tree.
- Above 5 requests nobody drafts, but the drafter still reads every request's context so that drafting can resume.
  That costs 5% to 7% of a decode step: 6.29 ms instead of 5.96 ms at 8 requests and 7.65 ms instead of 7.15 ms at 16
  (the same package with and without its drafter, ONNX Runtime main). A deployment that always serves more requests than
  that should turn the drafter off with an empty `model.dflash2.filename` in `genai_config.json`.

### What each change contributes

One thing changes per row and everything else stays the same: H200, ONNX Runtime `main`, UBTree drafter with adaptive trees,
SPEED-Bench and LiveCodeBench prompts. The timings come from runs on a GPU that no other process used, and a comparison pairs
runs on the same GPU.

| Change | Effect |
|---|---|
| Engine: compaction of a tree's accepted path in one launch | 31.8 -> 2.4 us of GPU time per tree step |
| Engine: vectorized tree build | 18.2 -> 10.2 us of CPU time per round, on lattices recorded from real requests |
| Package: short INT4 scales and the smaller drafter graph | 7.51 -> 7.39 ms per round (1 request, greedy) |
| Package: `max_verify_rows` 16 instead of no limit | 707 -> 773 tok/s greedy and 645 -> 730 at temperature 1.0 (4 requests) |
| ONNX Runtime: microsoft/onnxruntime#34818 | 8.55 -> 7.39 ms per round (1 request, greedy), 695 -> 773 tok/s (4 requests, greedy) |

The two Engine changes save about 0.04 ms of a round (0.5%) and do not change the generated tokens. A comparison of the
complete older and newer stacks (562 requests, one at a time: 507 -> 595 decode tok/s greedy, 441 -> 516 at temperature 1.0)
changed ONNX Runtime, GenAI and the package together, and most of it comes from ONNX Runtime.

### FP8 prefill: speed and quality

The same package and runtime with `--fp8-prefill off` and `on`:

| | INT4 prefill | FP8 prefill |
|---|---:|---:|
| Time to first token of an 8K / 16K / 32K / 100K prompt, 8,192-row chunks | 0.78 / 1.46 / 3.00 / 10.8 s | 0.46 / 0.95 / 1.99 / 7.5 s |
| KLD of the rows inside a prompt | 0.0160 | 0.0214 |
| KLD of the last 3,072 rows of a 64K prompt | 0.0235 | 0.0269 |
| KLD of the 1,024 tokens decoded after a 64K prompt | 0.0123 | 0.0124 |
| LongBench v2, 384 questions with prompts of 10K to 200K tokens | 251 correct | 260 correct |
| MMLU-Pro 200 | 170 correct | 170 correct |
| Peak VRAM, 261K-token request | 25.3 GiB | 25.3 GiB |

- FP8 costs precision in the rows inside a prompt. The tokens after it run on the INT4 kernels, and the KV cache that the FP8
  kernels wrote does not change their KLD.
- The benchmark scores are one greedy run each. On LongBench v2, 18 questions were right only with FP8 and 9 only with INT4,
  which shows no loss and does not prove a gain.
- LiveCodeBench v6 with FP8 prefill, one rollout per problem: 156 of 175 solved, against 158 for the package before the short
  scales. One rollout does not show whether that difference is noise.
