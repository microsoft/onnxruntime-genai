# Florence-2 Base and Base-FT

Export the original `microsoft/Florence-2-base` checkpoint with Model Builder:

```bash
python -m onnxruntime_genai.models.builder -m microsoft/Florence-2-base -o florence-cpu -p fp32 -e cpu
python -m onnxruntime_genai.models.builder -m microsoft/Florence-2-base -o florence-cuda -p fp16 -e cuda
python -m onnxruntime_genai.models.builder -m microsoft/Florence-2-base -o florence-webgpu -p fp32 -e webgpu
python -m onnxruntime_genai.models.builder -m microsoft/Florence-2-base -o florence-webgpu-fp16 -p fp16 -e webgpu
```

Keep both ONNX graphs, their external data, and the tokenizer and image processor files in the exported directory.
The exporter reads safetensors, tokenizer assets, and image metadata without executing Hub model code or requiring torchvision. To reproduce the qualified Base exports, append `--extra_options base_revision=5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac`.

To export the fine-tuned checkpoint, use `-m microsoft/Florence-2-base-ft` with `--extra_options base_revision=f6c1a25888ffc1d945ee8a1a77ac833c7303d46e` and a separate output directory. Both checkpoints use the same task prompts and runtime flow, but their results can differ because their weights differ.

Separate LoRA adapters (`adapter_path`) are not supported; merge them into the checkpoint before exporting.
If overriding `filename`, use a portable `.onnx` basename other than `encoder.onnx` for the decoder. Florence-2 does not support omitting embeddings or the language model head, pruning logits, or exporting hidden states.

The CUDA package requires the ONNX Runtime CUDA plugin EP and the matching GenAI CUDA add-on. WebGPU packages
require the ONNX Runtime WebGPU plugin EP. FP16 requires `shader-f16` and need not produce the same tokens as FP32.
Use `-p fp32` for FP32 weights and I/O; Florence-2 does not support overriding an FP16 export to FP32 I/O.
The encoder and decoder use the same provider. To pass an explicit plugin library path:

```bash
python examples/python/florence2.py -m florence-cuda -i photo.jpg -t '<OD>' --ep-path /path/to/libonnxruntime_providers_cuda.so
python examples/python/florence2.py -m florence-webgpu -i photo.jpg -t '<OD>' --ep-path 'C:\path\to\onnxruntime_providers_webgpu.dll'
```

For CPU, use `-m florence-cpu` and omit `--ep-path`.

Pass one image and one task prompt through `MultiModalProcessor`, then pass its named tensors to a fresh `Generator`.
Florence-2 is an encoder-decoder model: image features and source tokens go to the encoder, not to the generated
sequence. `max_length` budgets for the decoder's two seed tokens and the terminal EOS. Use the processor's decoder to
preserve location markers. Remove the `[2, 0]` seed and any terminal EOS (`2` in the original checkpoint) present in the
returned sequence before decoding answer text.

Tasks include `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`, `<OCR>`, `<OCR_WITH_REGION>`, `<OD>`,
`<DENSE_REGION_CAPTION>`, and `<CAPTION_TO_PHRASE_GROUNDING>` followed by a caption. Results are token sequences;
the example demonstrates parsing boxes and OCR quadrilaterals using the original image dimensions. It is not a
general-purpose parser for every Florence task.
The example requires Pillow only when reading image dimensions for region parsing.

The processor also expands `<REGION_PROPOSAL>` without a suffix; `<OPEN_VOCABULARY_DETECTION>` and
`<REFERRING_EXPRESSION_SEGMENTATION>` followed by text; and `<REGION_TO_SEGMENTATION>`,
`<REGION_TO_CATEGORY>`, `<REGION_TO_DESCRIPTION>`, and `<REGION_TO_OCR>` followed by a region in
Florence's `<loc_N>` token format. The example prints raw text for these tasks; it does not encode region coordinates
or parse segmentation polygons.

Generation is single-image and greedy. Unlike the Hugging Face model-card example, beam search and n-gram blocking
are not enabled. Batching, guidance, graph capture, and continuing a generator with another prompt or image are not supported.

To run the real-model integration tests, place each export under `florence-2-base` or `florence-2-base-ft` in the test models directory, using the `fp32/cpu`, `fp16/cuda`, `fp32/webgpu`, or `fp16/webgpu` subdirectory. Register the relevant plugin and run
`python -m pytest test/python/test_onnxruntime_genai_api.py -k florence2 --test_models <test-models-dir>`.
Use an installed `onnxruntime-ep-cuda` package or set `ORT_CUDA_PLUGIN_EP_PATH` to the source-built plugin library.
For WebGPU, install `onnxruntime-ep-webgpu`, register the library before running pytest in the same process, or set `ORT_WEBGPU_PLUGIN_EP_PATH` to the source-built plugin library.
To export the pinned Base checkpoint and compare seed and cached-step logits, set `FLORENCE2_BASE_REFERENCE` to a trusted local snapshot of the pinned revision and `FLORENCE2_BUILDER_PYTHON` to the Python interpreter in a separate environment with the Model Builder dependencies. Run `python -m pytest test/python/test_onnxruntime_genai_api.py -k florence2_cached_logits` from the reference environment with Transformers 4.57.6 and PyTorch. The test exports offline, reloads the new package, and runs the checkpoint's Python reference implementation. The CUDA case requires a registered plugin device and does not accept classic CUDA fallback.
