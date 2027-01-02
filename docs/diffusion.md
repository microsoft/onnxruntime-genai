# Stable Diffusion 1.5

GenAI runs text-to-image with ONNX Runtime 1.28 or later and the matching standalone CUDA plugin. It uses a GenAI model package containing the CLIP text encoder, UNet, PNDM update graph, VAE decoder, tokenizer, and the checkpoint's image checker. PyTorch and Diffusers are build/reference dependencies, not runtime dependencies.

```python
import onnxruntime_genai as og

og.register_execution_provider_library("CUDA.Diffusion", "/path/to/libonnxruntime_providers_cuda.so")
config = og.Config("/path/to/sd15-genai")
model = og.Model(config)
diffuser = og.Diffuser(model)

image = diffuser.generate("A stone bridge at dawn", seed=0)
flagged = diffuser.check(image)
rgb = image.pixels  # Read-only uint8 array with shape (height, width, 3).
```

Default generation uses 512×512, 20 PNDM steps, and guidance 7.5. Pass `negative_prompt`, `width`, `height`, `steps`, `guidance_scale` or `seed` to override. When omitted, the seed is generated and reported as `image.seed`. A seed reproduces the initial noise, not necessarily bitwise-identical pixels across runs: the optimized CUDA group-normalization kernels are nondeterministic. Dimensions must be multiples of 64 between 256 and 1024. The checker loads on demand using the model's CUDA settings; it does not change pixels or enforce a policy.

Prompts must be valid UTF-8. The native CLIP tokenizer applies NFC, folds character width and typographic quotes, and normalizes whitespace and semicolon-terminated HTML entities in plain text. Version-1 packages built without `tokenizer/html_entities.json` still load, but do not decode HTML entities until repackaged. The runtime does not attempt `ftfy`'s heuristic recovery of text decoded with the wrong character encoding.

In C++ use `OgaConfig::Create`, `OgaModel::Create`, `OgaDiffuser::Create`, `Generate` and `Check`. Initialize the C request options to zero and set `struct_size` to `sizeof(OgaImageGenerationOptions)` before setting fields. The C functions are `OgaCreateDiffuser`, `OgaDiffuserGenerate`, `OgaDiffuserCheck`, and the image view and destroy helpers in `ort_genai_c.h`.

Separate diffusers sharing a loaded model can accept requests concurrently; actual GPU execution depends on the provider and stream. One diffuser accepts only one active operation. Progress callbacks run synchronously on the caller's thread and receive `(completed, total, preview)`; return `False` to cancel. `preview` is normally `None`. Set `preview_interval` to opt into intermediate RGB previews, which add VAE decode and readback. The PNDM startup uses an extra denoiser evaluation, so progress counts evaluations, not nominal steps. Cancellation is cooperative between evaluations and stages and does not return a partial final image.

## Reproducible build

Use the local Diffusers-format snapshot of `stable-diffusion-v1-5/stable-diffusion-v1-5` at revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, including its `safety_checker` and `feature_extractor` directories. The build recipe uses `diffusers==0.38.0`, `transformers==4.57.6`, `torch==2.11.0`, `optimum==2.1.0`, `optimum-onnx==0.1.0`, `onnx==1.24.0`, `onnx-ir==1.2.0`, `onnxruntime==1.32.0` and `numpy==2.3.5` in an isolated export environment. The export-time ORT wheel is not the GenAI runtime library.

```bash
optimum-cli export onnx --model "$snapshot" --task text-to-image --opset 18 "$exported_fp32"
python -m onnxruntime.transformers.models.stable_diffusion.optimize_pipeline \
    -i "$exported_fp32" -o "$exported_fp16" --float16 --use_external_data_format
PYTHONPATH=src/python/py python -m models.diffusion \
    --input "$exported_fp16" --checkpoint "$snapshot" --output "$package"
```

For the FP32 reference package, pass `"$exported_fp32"` to the last step. Build ORT core and the standalone CUDA plugin from the same revision with `onnxruntime_BUILD_CUDA_EP_AS_PLUGIN=ON`. The fused FP16 export needs a CUDA plugin whose `SkipGroupNorm` kernel selects the skip path using the operator type, not the graph node name. Set `ORT_LIB_PATH` on Linux or macOS to use the exact ORT core library. Register the plugin before constructing the model and keep it registered until all models and diffusers using it have been destroyed. The legacy and standalone CUDA libraries have the same filename.

For an H200 build of ORT with CUDA 12.8 and cuDNN, set `ort_source`, `ort_build`, `cuda_home` and `cudnn_home` to absolute paths:

```bash
bash "$ort_source/build.sh" --update --config Release --build_dir "$ort_build" --cmake_generator Ninja \
    --build_shared_lib --enable_pybind --use_cuda --cuda_home "$cuda_home" --cudnn_home "$cudnn_home" \
    --cmake_extra_defines onnxruntime_BUILD_CUDA_EP_AS_PLUGIN=ON CMAKE_CUDA_ARCHITECTURES=90 \
    CMAKE_CUDA_FLAGS=--diag-suppress=970,2189
cmake --build "$ort_build/Release" --parallel \
    --target onnxruntime onnxruntime_providers_cuda_plugin onnxruntime_pybind11_state
```

The diagnostic flags are for CUDA 12.8 compiling the upstream dependency headers. The architecture setting is H200-specific; build for the actual client GPU when measuring on a client.

Build the GenAI CUDA add-on with `python build.py --config Release --use_cuda --cuda_home "$cuda_home" --ort_home "$ort_home"`, where `"$ort_home/include"` contains the matching ORT session headers and `"$ort_home/lib"` contains the built core library.

Qualification uses `benchmark/python/reference_sd15_images.py` to prepare fixed-latent RGB fixtures. Pass `--component-fixtures` to also write FP32 tensors for CLIP, the first UNet evaluation, every PNDM update, and the final VAE decode. Use `benchmark/python/qualify_diffusion_component.py` to check tensor parity and placement. Set `ORTGENAI_TEST_SD15_CUDA_PACKAGE` (FP32), `ORTGENAI_TEST_SD15_FP16_PACKAGE`, and `ORTGENAI_TEST_SD15_REFERENCES`, and pass the absolute `--ep_dir` containing the standalone plugin to the native test runners. Python GPU tests additionally read `ORTGENAI_TEST_CUDA_PLUGIN` (the exact library path).

Use `benchmark/python/benchmark_sd15.py "$package" "$plugin" --ort-source "$ort_source" --cuda-home "$cuda_home"` to measure first-image and warm latency with recorded artifact hashes. Set `ORT_LIB_PATH` explicitly, and pass `--cudnn-home "$cudnn_home"` if cuDNN is installed separately. Use separate runs for `--profile-prefix`, `--sample-vram`, or optional checker and preview costs (`--checker` and `--preview-interval`). The VRAM result is a sampled per-process peak, not an allocation trace or a supported minimum. Run client hardware measurements separately from engineering GPU tests.

## FLUX.2 [klein] 4B (distilled)

The CUDA path uses the same `Config`, `Model`, and `Diffuser` APIs. It supports text-to-image and, with an optional package component, single-reference image editing. Both use the standalone CUDA plugin, four FlowMatch Euler steps, guidance scale 1.0, and no negative prompt. Text-to-image defaults to 512×512. Dimensions must be multiples of 16 between 256 and 1024. The package has no image checker. This path does not support quantization, batching, or other execution providers.

Use the local Diffusers-format snapshot of `black-forest-labs/FLUX.2-klein-4B` at revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`. In a Python 3.12 virtual environment, install PyTorch 2.11.0 (CPU for export only or CUDA 12.8 for export and reference generation), then install the pinned export dependencies. Run these commands from the GenAI repository root:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
python -m pip install -r benchmark/python/requirements-flux2-klein.txt
export PYTHONPATH="$PWD/src/python/py"
python benchmark/python/export_flux2_klein.py "$klein_snapshot" "$klein_components"
python -m models.flux2_klein \
    --input "$klein_components" --checkpoint "$klein_snapshot" --output "$klein_package"
```

The exporter and reference generator verify the pinned checkpoint, including the shard index, and reject alternate files that could override the expected weights. The exporter emits `text_encoder.onnx` (Qwen conditioning from IDs and the attention mask, including padded positions), `denoiser.onnx` (BF16 joint denoising with text and image position IDs), and `vae_decoder.onnx` (packed latents to FP32 RGB in the range [−1, 1]). The VAE decodes in BF16 except for three nearest-neighbor `Resize` operations, which use FP32 because the matched CUDA plugin does not support BF16 `Resize`. Keep each component with its own external data and the generated `klein_export.json`. The packager checks component hashes against that manifest to catch accidentally mixed exports, validates the graph interfaces, and emits the BF16 Euler update. The manifest is a consistency check for outputs from the trusted exporter, not a signature for third-party artifacts.

Klein was qualified with ORT revision `86fcb4d67abf59595abe32516c9c89148798cc3e` and the standalone CUDA 12.8 plugin built from the same revision. Generate the 256×256 and 320×256 fixed-latent fixtures with `python benchmark/python/reference_flux2_klein.py "$klein_snapshot" "$fixtures"`. Set `ORT_LIB_PATH` to the matched runtime, set `ORTGENAI_TEST_CUDA_PLUGIN` to the exact standalone plugin, and point `ORTGENAI_TEST_KLEIN_CUDA_PACKAGE` and `ORTGENAI_TEST_KLEIN_REFERENCES` to the generated directories. Use `ORTGENAI_REQUIRE_KLEIN_CUDA=1` for qualification so missing inputs fail instead of skipping. Run `engine_unit_tests --ep_dir "$ep_dir" --gtest_filter=DiffusionImageTests.KleinCudaMatchesPinnedReference` and `python -m pytest -q --noconftest test/python/test_diffusion.py::test_klein_uses_shared_diffuser_api`.

The **FLUX.2 Klein CUDA qualification** workflow can be dispatched once the workflow file exists on the repository's default branch. Configure `KLEIN_CUDA_QUALIFICATION_ROOT` on the A10 runner with the pinned `checkpoint/`, matched `ort/include/` and `ort/lib/`, a standalone CUDA plugin in `ep/` built for SM 86, the CUDA 12.8 toolkit in `cuda/`, and cuDNN libraries in `cudnn/lib/`. An SM 90a-only plugin cannot run on the A10. The workflow executes the BF16 Euler graph on the plugin with CPU fallback disabled before exporting the full package. Before the workflow is dispatchable, use the local export, reference generation, and test commands in this section with a matched plugin built for your GPU.

### Editing with a reference image

Add `--image-editing` to the 4B export command above, then package the components as usual. The editing package adds `vae_encoder.onnx` and its own external weights. The same denoiser processes both modes. Omitting the reference still generates from text alone, including with older text-only packages.

```python
import numpy as np
from PIL import Image

# Decode and size the input before calling GenAI. This example assumes a supported size.
reference = np.asarray(Image.open("reference.png").convert("RGB"))
result = diffuser.generate("Make the red ball blue and leave the background unchanged.",
                           reference_image=reference, seed=42)
Image.fromarray(result.pixels).save("edit.png")
```

Pass one contiguous `uint8` NumPy array shaped `(height, width, 3)`. C and C++ callers can set `OgaImageGenerationOptions.reference_image` to a borrowed `OgaRgbImageInput`, optionally with padded rows. Both reference sides must be multiples of 16 between 256 and 1024; GenAI does not resize, crop, or decode reference images. If omitted, each output dimension defaults to the corresponding reference dimension. Callers must not modify the reference pixels until generation returns.

If large edits run out of GPU memory, try setting `session.use_env_allocators` to `"1"` under `diffusion.session_options` before loading the model. This lets the component sessions share the ONNX Runtime allocator; the editing package does not change the default.

For fixed-latent qualification, add `--image-editing` to the reference generator command. Set `ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE`, `ORTGENAI_TEST_KLEIN_EDIT_REFERENCES`, and `ORTGENAI_REQUIRE_KLEIN_EDIT_CUDA=1`. Run `DiffusionImageTests.KleinEditCudaMatchesPinnedReference` with the matched plugin and `test_klein_edit_uses_shared_diffuser_api` in the Python diffusion tests.

To check C ABI compatibility locally, set `ORTGENAI_TEST_KLEIN_TEXT_ONLY_CUDA_PACKAGE` to a package built without `--image-editing`, then run `unit_tests --ep_dir "$ep_dir" --gtest_filter=DiffusionApiTests.TextOnlyKleinKeepsTheV1OptionsPrefix`.

## FLUX.2 [klein] 9B (distilled)

Use the same export, packaging, and reference commands with the local Diffusers-format snapshot of `black-forest-labs/FLUX.2-klein-9B` at revision `1498bcb8aaebb230bae82c34b02ecc4087beebac`. The checkpoint is gated and licensed under the FLUX Non-Commercial License; keep its `LICENSE.md` with the snapshot and package. Use the `text_encoder/`, `transformer/`, `vae/`, `tokenizer/`, and `scheduler/` directories from the pinned revision, including both shard indexes. The exporter selects the variant from the checkpoint and the packager emits `flux2-klein-9b`; don't mix the 9B denoiser or Qwen3-8B conditioning graph with 4B components.

9B uses the same Diffuser API, four steps, guidance 1.0, image sizes, and mixed-precision VAE as 4B. Run the same packaged-graph and CUDA parity tests with the 9B package and its own fixed-latent fixtures on a GPU with enough VRAM for the BF16 model, such as H200. The 4B A10 qualification workflow remains unchanged.

## FLUX.2 [dev]

Use the same commands with the local `black-forest-labs/FLUX.2-dev` snapshot at revision `e8af80c9dd820ab07ee4171d024f03e5c4b3024b`. The exporter produces BF16 Mistral3 text conditioning and a BF16 denoiser with an FP32 guidance input. Keep `prompt_template.txt` alongside the exported graphs: it contains the pinned Pixtral text-to-image template and is part of the export manifest. The packager emits `flux2-dev` and requires and copies the pinned `LICENSE.md`. The checkpoint is gated; follow its license when using or distributing weights.

Use the same Diffuser API, default 512×512 size, and dimension limits as Klein. Dev defaults to 50 steps and guidance 4.0. It accepts 1 to 1000 steps and nonnegative guidance that remains finite after the denoiser's BF16 scaling (up to approximately 3.38 × 10³⁵). It uses embedded guidance, not a second denoiser pass, and does not support negative prompts, prompt upsampling, or reference images. The BF16 text encoder, denoiser, and decoder sessions remain resident together. Allow disk space for the checkpoint, exported weights, and packaged copy.

The reference script generates fixed-latent cases at 256×256, 320×256, and 1024×1024 for dev. This requires CUDA with PyTorch's cuDNN SDPA backend for the text encoder. Point `ORTGENAI_TEST_DEV_CUDA_PACKAGE` and `ORTGENAI_TEST_DEV_REFERENCES` to the package and reference directories, and set `ORTGENAI_REQUIRE_DEV_CUDA=1`. Run `DiffusionImageTests.DevCudaMatchesPinnedReference` and `test/python/test_diffusion.py::test_dev_uses_shared_diffuser_api` with the matched standalone CUDA plugin described above.

## FLUX.3 Image Klein (distilled)

Use the BF16 Diffusers-format checkpoint of `black-forest-labs/flux-3-image-klein` at revision `3b767ff9b5261d71645e2ec49d87d298d955238d`. The export uses `text_encoder/`, `transformer/`, and `vae/` from that snapshot, not the raw weights at its root. Keep `LICENSE.md`, `NOTICE.md`, and the text encoder license with the checkpoint. Use a separate Python environment from FLUX.2:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
python -m pip install -r benchmark/python/requirements-flux3-image-klein.txt
export PYTHONPATH=src/python/py
python benchmark/python/export_flux3_image_klein.py "$snapshot" "$components"
python -m models.flux3_image_klein --input "$components" --checkpoint "$snapshot" --output "$package"
```

The package uses the same `Config → Model → Diffuser` API and standalone CUDA plugin. It defaults to 1024×1024 and 16 steps. Each side must be a multiple of 16 between 256 and 1024; explicit step counts can be 1 to 1000. Use a full scene caption. The separate prompt upsampler, reference-image editing, quantized variants, and classifier-free guidance are not included. Leave `negative_prompt` empty and omit `guidance_scale` (or set it to `1.0`).

The text encoder concatenates eight Qwen3-VL hidden-state taps and right-pads to a multiple of 80, capped at 8192 tokens. The flow-map denoiser takes the current and target timesteps from a constant-shift schedule and uses half-step image RoPE coordinates. The runtime reuses the FLUX Euler update, CUDA bindings, and VAE decode path. Each weighted component owns its external-data file.

Generate fixed-latent reference images with `python benchmark/python/reference_flux3_image_klein.py "$snapshot" "$references"`. Set `ORTGENAI_TEST_FLUX3_CUDA_PACKAGE`, `ORTGENAI_TEST_FLUX3_REFERENCES`, `ORTGENAI_TEST_CUDA_PLUGIN`, and `ORTGENAI_REQUIRE_FLUX3_CUDA=1`. Then run `engine_unit_tests --ep_dir "$ep_dir" --gtest_filter=DiffusionImageTests.Flux3ImageKleinCudaMatchesPinnedReference` and `python -m pytest -q --noconftest test/python/test_diffusion.py::test_flux3_image_klein_uses_shared_diffuser_api` using the matching ORT core library. The fixed-latent cases cover 256×256, 320×256 with a longer caption and explicit step count, and the default 1024×1024 size.

On a shared H200, five warm 16-step requests with an 80-token padded caption gave medians of 1.08 s at 512×512 and 3.26 s at 1024×1024. Sampled peak process VRAM was 20.8 GiB and 28.8 GiB, respectively. These measurements used ONNX Runtime based on `86fcb4d67abf59595abe32516c9c89148798cc3e` and a locally patched standalone CUDA 12.8 plugin (SHA-256 `59038e22588080f2a1b6e327d3a42b35918266f862c4dd5beb9048bae993de98`). The local changes covered an experimental cuDNN dense Attention path and SkipGroupNorm detection by node op type. This is not a clean upstream benchmark. The experimental cuDNN path was disabled in profiling: the denoiser used Flash Attention, ran only shape operations on CPU, and had no denoiser or scheduler host copies.
