# DSpine2 fused ops (`com.dspine2`)

The DSpine2 drafter exported by [`dspine2_onnx.py`](../dspine2_onnx.py) is ~2100 small ONNX nodes (~1560 CUDA kernels per
step, ~4.9 ms per drafter graph replay). This directory replaces regions of that graph with fused ONNX Runtime custom ops
(CUDA EP, lite custom-op API, domain `com.dspine2`) built into `libdspine2_ops.so`; with every region fused and the GEMMs in
INT4 the drafter is 128 nodes and 134 kernels per replay (0.92 ms on an H200, DFlash2: 0.43 ms) and stays token-identical to the
unfused graph on the validation prompts (the INT4 weights flip a few near-tie tokens).

A *region* is a group of methods of `Dspine2Onnx` that has a fixed tensor contract (shapes and dtypes) and a plain
torch reference implementation, the `*_reference` method of the same name. Regions are selected with
`Dspine2Onnx(..., fused=("qsa", "gdn", "hop", "tail", "shortlist", "prologue", "glue"))`; a fused region calls
`dspine2_ops/regions/<region>.py` instead of its reference, so the regions are independent of each other and each one can
be developed, tested and benchmarked alone.

| region | module | what it covers | reference methods | ops (`com.dspine2`) |
| --- | --- | --- | --- | --- |
| `qsa` | `regions/qsa.py` | QSA reader (block-position tables, q/k norm + rotary, INT8 KV gather + attention with sink, gate, `o_proj`, stats) | `_qsa_prepare`, `_qsa` | `QsaPrepare`, `QsaInputs`, `QsaCore` |
| `gdn` | `regions/gdn.py` | GDN reader (projections, tap convolution, delta-rule over the committed state, gated norm, `out_proj`) | `_gdn` | `GdnPrep`, `GdnCoreRo`, `GdnCoreWy` |
| `hop` | `regions/hop.py` | QSP bridge hops (cluster routing, dynamic logits, expected embedding, hop attention, spine, write-back, steer) | `_hop` | `HopReadGd`, `HopReadUp`, `HopRoute`, `HopExpect`, `HopAttn0`, `HopAttn`, `HopWrite` |
| `tail` | `regions/tail.py` | the 7 sequential tail steps over the candidate shortlist (one persistent kernel) | `_tail_steps` | `TailSteps`, `TailStepsQ4` (4-bit weights) |
| `shortlist` | `regions/shortlist.py` | final norm, p1 projection and the vocabulary shortlist | `_p1_shortlist`, `shortlist` | `SlTile`, `SlSelect` |
| `prologue` | `regions/prologue.py` | rolling GDN tap history, initialisation of the block states and the per-layer context injections | `_gdn_history`, `_prologue` | `ProGdnHistory`, `ProEmbedNorm`, `ProMid`, `ProPack`, `ProFinish` |
| `glue` | `regions/glue.py` | per-layer norms / convolutions / gates around the readers and the MLP block | `_attn_pre`, `_attn_mix`, `_layer_tail` | `GluePre`, `GlueOadapt`, `GlueOadaptGate`, `GlueTailA`, `GlueSwiglu`, `GlueTailC` |

The big projections stay ordinary `Gemm` nodes of the graph (QKV / `o_proj`, the hop and MLP projections, the p1 / `lm_head`
projection, the prologue GEMMs): the post-export pass of [`dspine2_quantize.py`](../dspine2_quantize.py) turns them into
prepacked INT4 `MatMulNBits` (`--quant int4`). Weights that an op reads itself are *not* visible to that pass and stay BF16
(the embedding and `lm_head` rows gathered by the hop and tail ops, the small hop read/up matrices, ...), except the six
tail GEMV weights, which the exporter packs as 4-bit for `TailStepsQ4` when the policy asks for 4 bits for all of them
(`QuantPolicy.tail_int4()`, `Dspine2Onnx(options={"tail_weights": "int4"})`).

`gdn_w_all_*` (the fused GDN projection) has 17 rows. ORT's `MatMulNBits` serves 17 to 24 rows of its shape with the tensor-core
GEMV (about 10 us for the `Wy` layers); an ORT without that takes a CUTLASS tactic (20.0 us, against 17.4 us in BF16).

`Dspine2AuxRows` (`ops/aux_rows.cu`) is the one op of the *target* graph: it builds the wide `aux_hidden_states` output.

The two tail ops are persistent kernels with software grid barriers (one CTA per SM, all resident): `TailSteps` needs at least
64 SMs, `TailStepsQ4` at least 128 SMs (its packed weights are laid out for 128 CTAs); the host op throws otherwise.

Below sm_90 (an RTX 4090 has the 128 SMs) three ops take kernels without clusters and bulk copies: `TailStepsQ4` its compact
layout, `ProMid` two kernels instead of one (`DSPINE2_PRO_LEGACY_MID=1` selects them on any device) and `GdnCore` one CTA per
head. `--arch 89,120` builds one library for the RTX 4090 and the RTX 5090.

## Layout

```
dspine2_ops/
  common.h  library.cu     shared helpers, ORT entry point (RegisterCustomOps); do not edit when adding an op
  build.py                 builds libdspine2_ops.so (nvcc), `python build.py --out <lib> ops/<mine>.cu`
  schema.py                `custom_op(...)`: onnxscript handle of a com.dspine2 op for the translation tables
  testing.py               OpRunner / GraphRunner / export_module: ORT sessions over torch CUDA tensors
  ops/<name>.cu            CUDA kernels + the ORT kernel structs, registered with DSPINE2_REGISTER_OP
  regions/<region>.py      torch custom ops (eager = reference math), fake impls, ONNX translations, dispatch functions
  tests/test_<name>.py     parity + CUDA-graph + micro-benchmark tests
```

## The pattern of a fused op

`regions/qsa.py` holds the smallest worked example, `dspine2::qsa_inputs` / `Dspine2QsaInputs` (`ops/qsa_inputs.cu`,
`tests/test_qsa.py`):

1. **torch op** `@torch.library.custom_op("dspine2::<name>", mutates_args=())` whose body is the reference math (so the
   eager model, the exporter and the parity tests share one definition), plus `@<op>.register_fake`.
2. **translation** `custom_op("Dspine2<Name>", [inputs], [outputs], {attr: ATTR.FLOAT})` (from `dspine2_ops.schema`)
   called as `node(x, ..., attr=value, _outputs=N)`, and `TRANSLATIONS = {torch.ops.dspine2.<name>.default: translate}`.
   `onnx_translation_table(fused)` merges the `TRANSLATIONS` of every fused region into the exporter.
3. **kernel** in `ops/<name>.cu`: a struct `Kernel(const OrtApi*, const OrtKernelInfo*)` that reads attributes once and
   `Compute(OrtKernelContext*, const Ort::Custom::Tensor<T>& in..., Ort::Custom::Tensor<T>& out...)`, registered with
   `DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<Kernel>("Dspine2<Name>", dspine2::kProvider))`. Supported tensor
   element types: `BF16`, `FP16`, `float`, `int8_t`, `int32_t`, `int64_t`.
4. **dispatch function** in `regions/<region>.py` with the signature given by the region docstring (the reference
   signature with `model` first): it reads the weights from `model.draft` / `lp` (they are `Parameter`s, so they become
   graph initializers and arrive as op inputs), calls the torch ops and returns what the reference returns.
   A region may define `setup(model)` to add parameters (repacked weights, constant tables) to `model.params`.

Rules for a kernel that runs inside the drafter session (the whole drafter is captured into one CUDA graph):

* launch every kernel on `Stream(context)`; no host synchronisation, no host reads of device data, no `cudaMalloc` /
  `cudaFree` (outputs come from ORT's allocator: `Alloc(tensor, shape)`); scratch space is an extra op output that the
  translation drops, flags / counters are zeroed with `cudaMemsetAsync` on the same stream (or reset by the kernel itself);
* everything that varies between steps is data (`num_rows`, `committed_length`, ids ...); shapes are static except the
  KV-cache capacity axis of `key_N` / `value_N`;
* mirror the BF16 rounding points of the reference (`RoundBf16`, `.bfloat16()` / `.float()` round trips) so that the
  drafter stays token-identical; accumulate in FP32; reductions may differ from torch in order (one BF16 ulp is fine);
* target the default `sm_90` build (`--arch 80,90` must keep compiling); keep the number of kernels per op small and
  prefer one fused kernel over a chain, but never trade correctness or graph-capture safety for it.

## Build, test, benchmark

```bash
python build.py --out /tmp/x/libdspine2_ops.so                          # every ops/*.cu (sm_90, needs nvcc 13.x); --arch 80,90 must compile too
python build.py --out /tmp/x/libdspine2_ops.so ops/<mine>.cu            # only the listed ops (+ library.cu)
export DSPINE2_OPS_LIB=/tmp/x/libdspine2_ops.so
python -m pytest -q -p no:cacheprovider tests/test_<mine>.py            # needs a CUDA GPU, torch, onnxruntime (CUDA plugin EP)
```

Rebuild the library whenever a `.cu` changes: the number of outputs a kernel declares is part of its ONNX schema and must
equal the count the Python translation uses. `DSPINE2_SESSION_CONFIG=<package>/genai_config.json` makes the tests run with
the drafter session options of a package (`ep.cuda.*`). `DSPINE2_GDN_LEGACY_CORE=1` selects the generic GDN core kernel that
sm < 90 devices use (the default is the cluster/TMA kernel).

Every op has (a) a parity test against the reference at the real shapes with random but representative inputs, both
eager (`OpRunner(...).run()`) and as a captured CUDA graph (`cuda_graph=True`), (b) an export test (module calling the
torch op → `export_module` → `GraphRunner`) and (c) a micro-benchmark `OpRunner(..., cuda_graph=True, repeat=50).time_us()`
(µs per op inside a long kernel chain, the number that matters for the drafter).

Whole drafter: `Dspine2Onnx(draft, kv_scales=..., fused=("<region>", ...))` exported with `export_onnx`;
`build_dspine2_package.py --fused ...` ships `libdspine2_ops.so` next to the model and sets
`"custom_ops_library": "libdspine2_ops.so"` in the drafter `session_options` of `genai_config.json`.
