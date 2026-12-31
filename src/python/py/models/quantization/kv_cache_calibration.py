# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Calibrate symmetric KV-cache scales for the ONNX Runtime GenAI model builder.

Quantizing the KV cache (``extra_options["kv_cache_quant_scheme"]``) requires per-layer
scales, supplied to the builder through ``extra_options["kv_cache_scale_file"]``. This
module produces that file.

It runs an **FP16/BF16-KV baseline** ONNX model (the same model built without
``kv_cache_quant_scheme``) over a set of calibration sequences, captures the
``present.<layer>.key`` / ``present.<layer>.value`` outputs -- post-RoPE K and raw V,
exactly the tensors the quantized attention node quantizes -- and computes
per-channel (or per-tensor) symmetric scales::

    scale = threshold / qmax     (qmax = 128 for INT8, 8 for INT4, 448 for FP8 E4M3)

where ``threshold`` per channel is the abs-max (``method="minmax"``), a high percentile of
``|x|`` (``method="percentile"``, tames outliers), or the clip point that minimizes the
quantization mean squared error (``method="mse"``). The output JSON is::

    {
        "scales": {"k_scales": [<per-layer>...], "v_scales": [<per-layer>...]},
        "layer_ids": [<model-layer-id>...]
    }

``layer_ids`` maps each scale entry to its model layer. It is contiguous for dense models and
sparse for hybrid models where only full-attention layers own a KV cache.

Typical two-step flow::

    # 1. build the FP16-KV baseline (no kv_cache_quant_scheme)
    python -m onnxruntime_genai.models.builder -m <hf_model> -o <baseline_dir> -p int4 -e cuda

    # 2. calibrate, then rebuild with the quantized KV cache
    python -m onnxruntime_genai.models.quantization.kv_cache_calibration \
        --model <baseline_dir> --tokenizer <hf_model> --out kv_scales.json
    python -m onnxruntime_genai.models.builder -m <hf_model> -o <final_dir> -p int4 -e cuda \
        --extra_options kv_cache_quant_scheme=int8_per_channel kv_cache_scale_file=kv_scales.json

Layer count, KV head count and head size are auto-detected from the baseline model.
Dense ``past_key_values.*`` and paged ``past_keys_*``/``past_values_*`` layouts are
supported. Paged capture preserves GPU cache aliases and reads only populated slots.

**Rotary models:** keep ``k_rotary_envelope=True`` (the default). K is quantized *after*
RoPE, and the low-frequency RoPE dimensions barely rotate inside a short calibration
window, so raw post-RoPE thresholds are only valid near the calibration length. See
:func:`_pair_envelope`. On gpt-oss-20b, disabling it inflates the K quantization RMS error
at position 32k by ~11x (0.86% -> 9.32%) and costs several points of accuracy on long
chain-of-thought workloads.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import functools
import importlib
import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _windows_cuda_dll_candidates(plugin_dll: str = "") -> list[str]:
    import glob as _glob  # noqa: PLC0415

    cand_dirs: list[str] = []
    if plugin_dll:
        cand_dirs.append(str(Path(plugin_dll).resolve().parent))
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        cand_dirs.extend([os.path.join(cuda_path, "bin"), os.path.join(cuda_path, "bin", "x64")])
    for p in sorted(_glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True):
        cand_dirs.extend([p, os.path.join(p, "x64")])
    cudnn_path = os.environ.get("CUDNN_PATH", "")
    if cudnn_path:
        cand_dirs.extend([os.path.join(cudnn_path, "bin"), os.path.join(cudnn_path, "bin", "x64")])
    for extra in os.environ.get("ORT_GENAI_DLL_DIRS", "").split(os.pathsep):
        if extra:
            cand_dirs.append(extra)
    return cand_dirs


def _is_windows() -> bool:
    return os.name == "nt"


@contextlib.contextmanager
def _windows_cuda_dll_directories(plugin_dll: str = ""):
    """Adds CUDA runtime DLL directories for one calibration session and removes them afterwards."""
    handles = []
    try:
        if _is_windows() and hasattr(os, "add_dll_directory"):
            for directory in _windows_cuda_dll_candidates(plugin_dll):
                if directory and os.path.isdir(directory):
                    handles.append(os.add_dll_directory(directory))
        yield
    finally:
        for handle in reversed(handles):
            handle.close()

# Diverse, long-form corpus spanning MMLU-ish domains (STEM, humanities, social science,
# reasoning). Passages are concatenated and sliced to TARGET_SEQ tokens so calibration covers
# the same post-RoPE position range that the eval context length exercises.
# Each passage is a single triple-quoted block; the line breaks below exist only for
# readability and are collapsed to single spaces when CORPUS is built.
_CORPUS_PASSAGES = [
    """
    The theory of general relativity, formulated by Albert Einstein in 1915, describes gravity
    not as a force but as the curvature of spacetime caused by mass and energy. Massive objects
    such as stars and planets warp the geometry of spacetime, and this curvature dictates how
    other objects move. The theory predicted phenomena such as the bending of light by gravity,
    the precession of Mercury's orbit, gravitational time dilation, and the existence of black
    holes and gravitational waves, all of which have since been confirmed experimentally.
    """,
    """
    In computer science, a hash table is a data structure that implements an associative array,
    mapping keys to values using a hash function to compute an index into an array of buckets.
    Collisions, where two keys hash to the same bucket, are resolved by chaining or open
    addressing. Under reasonable assumptions the average cost of lookup, insertion, and deletion
    is constant time, which makes hash tables one of the most widely used structures in practice,
    underpinning database indexes, caches, symbol tables in compilers, and set membership tests.
    """,
    """
    Photosynthesis is the process by which green plants, algae, and some bacteria convert
    sunlight, water, and carbon dioxide into glucose and oxygen. It occurs in two stages: the
    light-dependent reactions in the thylakoid membranes, which capture energy and produce ATP
    and NADPH, and the Calvin cycle in the stroma, which fixes carbon dioxide into sugars.
    Chlorophyll absorbs light most strongly in the blue and red parts of the spectrum, reflecting
    green light, which is why leaves appear green to the human eye under normal daylight.
    """,
    """
    The French Revolution began in 1789 and led to the end of the absolute monarchy, the rise of
    radical political factions such as the Jacobins, the Reign of Terror, and ultimately the
    ascent of Napoleon Bonaparte. It was driven by financial crisis, Enlightenment ideas about
    popular sovereignty and natural rights, and deep resentment of aristocratic privilege. The
    Declaration of the Rights of Man proclaimed liberty, equality, and fraternity, principles that
    reshaped European politics and inspired revolutionary and nationalist movements worldwide.
    """,
    """
    Quantum mechanics is the branch of physics that studies matter and energy at the scale of
    atoms and subatomic particles, where classical intuitions break down. Particles exhibit both
    wave and particle behavior, quantities such as energy are quantized, and the act of
    measurement affects the system. The Heisenberg uncertainty principle sets a fundamental limit
    on the simultaneous knowledge of position and momentum, while the Schrodinger equation
    governs how the wavefunction, encoding the probabilities of outcomes, evolves over time.
    """,
    """
    In economics, supply and demand describe how prices are determined in a competitive market.
    The demand curve slopes downward because consumers buy more of a good at lower prices, while
    the supply curve slopes upward because producers supply more at higher prices. The equilibrium
    price occurs where the two curves intersect, clearing the market. Shifts in demand or supply,
    caused by changes in income, preferences, technology, or input costs, move the equilibrium and
    explain phenomena such as shortages, surpluses, and the effects of taxes and price controls.
    """,
    """
    The human circulatory system transports oxygen, nutrients, hormones, and waste products
    throughout the body. The heart, a muscular pump, drives blood through arteries, capillaries,
    and veins. Oxygenated blood leaves the left ventricle through the aorta to the tissues, while
    deoxygenated blood returns to the right side of the heart and is pumped to the lungs for gas
    exchange. Red blood cells carry oxygen bound to hemoglobin, and the coordinated contraction of
    cardiac muscle is regulated by electrical signals originating in the sinoatrial node.
    """,
    """
    Machine learning models learn patterns from data by minimizing a loss function through
    iterative optimization such as gradient descent, generalizing from training examples to unseen
    inputs. Overfitting occurs when a model memorizes noise in the training set and fails to
    generalize; it is mitigated by regularization, early stopping, dropout, and larger or more
    diverse datasets. The bias-variance tradeoff captures the tension between models that are too
    simple to fit the data and models so flexible that they are sensitive to sampling noise.
    """,
    """
    In organic chemistry, the carbon atom's ability to form four covalent bonds allows it to build
    long chains, branched structures, and rings, giving rise to the vast diversity of organic
    molecules. Functional groups such as hydroxyl, carbonyl, carboxyl, and amino groups determine
    the chemical reactivity and physical properties of compounds. Isomers share a molecular formula
    but differ in connectivity or spatial arrangement, and stereochemistry, including chirality,
    profoundly affects how molecules interact with biological systems such as enzymes and receptors.
    """,
    """
    The United States Constitution, ratified in 1788, establishes a federal system that divides
    power between the national government and the states, and separates the national government
    into legislative, executive, and judicial branches. A system of checks and balances lets each
    branch limit the others: Congress writes laws and controls spending, the President enforces
    laws and commands the military, and the courts interpret laws and can strike down those that
    violate the Constitution. The Bill of Rights guarantees fundamental liberties such as speech.
    """,
    """
    Plate tectonics is the theory that Earth's rigid outer shell, the lithosphere, is divided into
    plates that move slowly over the more fluid asthenosphere beneath. At divergent boundaries
    plates pull apart and new crust forms; at convergent boundaries plates collide, producing
    mountains, volcanoes, and deep ocean trenches through subduction; and at transform boundaries
    plates slide past one another, generating earthquakes. This unifying theory explains the
    distribution of continents, the pattern of seismic activity, and the geologic history of Earth.
    """,
    """
    In probability theory, the central limit theorem states that the sum or average of a large
    number of independent, identically distributed random variables tends toward a normal
    distribution, regardless of the underlying distribution, provided the variance is finite. This
    result explains why the bell curve appears so often in nature and underpins much of statistical
    inference, including confidence intervals and hypothesis tests. The standard deviation of the
    sample mean shrinks in proportion to the inverse square root of the sample size as data grows.
    """,
    """
    The Industrial Revolution, beginning in Britain in the late eighteenth century, transformed
    economies from agrarian and handcraft production to machine-based manufacturing. Innovations
    such as the steam engine, the power loom, and improvements in iron and steel production raised
    productivity dramatically. Urbanization accelerated as workers moved to factory towns, living
    standards eventually rose, and new social classes emerged. The period also brought harsh labor
    conditions, child labor, and pollution, prompting reform movements, labor unions, and new laws.
    """,
    """
    In cell biology, mitochondria are membrane-bound organelles that generate most of the cell's
    supply of adenosine triphosphate, used as chemical energy. Through oxidative phosphorylation,
    electrons are passed along a chain of protein complexes in the inner membrane, pumping protons
    to create a gradient that drives ATP synthase. Mitochondria possess their own circular DNA and
    are thought to have originated from an ancient endosymbiotic bacterium, a hypothesis supported
    by their double membrane, independent replication, and similarities to modern prokaryotes.
    """,
    """
    Linguistics is the scientific study of language and its structure, encompassing phonetics,
    phonology, morphology, syntax, semantics, and pragmatics. Phonology studies sound systems,
    morphology the structure of words, syntax the rules that combine words into sentences, and
    semantics the meaning conveyed. Languages change over time through sound shifts, borrowing, and
    grammaticalization, and comparative methods reconstruct ancestral languages. Chomsky's theory
    of universal grammar proposed that humans share an innate capacity underlying all languages.
    """,
    """
    The greenhouse effect is the process by which certain gases in a planet's atmosphere, such as
    carbon dioxide, methane, and water vapor, trap heat by absorbing and re-emitting infrared
    radiation. This natural effect keeps Earth warm enough to support life, but human activities
    since the Industrial Revolution have increased greenhouse gas concentrations, enhancing the
    effect and driving global warming. Consequences include rising sea levels, more frequent
    extreme weather, ocean acidification, and shifts in ecosystems and agricultural patterns.
    """,
]

CORPUS = [" ".join(passage.split()) for passage in _CORPUS_PASSAGES]


def _get_quant_type_max(quant_type: str) -> float:
    """Return the qmax divisor for the given quant_type (int8/int4/fp8 prefix like int8_per_channel)."""
    qmax = {"int8": 128.0, "int4": 8.0, "fp8": 448.0}

    for key, maximum in qmax.items():
        if quant_type.startswith(key):
            return maximum

    raise ValueError(f"Unsupported kv_cache quant_type '{quant_type}' (expect int8/int4/fp8 prefix).")


def _pair_envelope(x: np.ndarray, num_kv_heads: int, head_size: int) -> np.ndarray:
    """Map post-RoPE K to its rotation-invariant per-pair envelope.

    RoPE rotates the channel pair ``(d, d + head_size/2)`` of each head as a 2-vector:

        k'_d(p)        =  k_d cos(theta_p) - k_{d+h} sin(theta_p)
        k'_{d+h}(p)    =  k_d sin(theta_p) + k_{d+h} cos(theta_p)

    A rotation preserves the pair norm, so ``||(k'_d, k'_{d+h})||`` does NOT depend on the
    position ``p`` and it upper-bounds ``|k'_d(p)|`` at *every* position. Calibrating the
    threshold on that norm therefore covers positions far beyond the calibration window.

    This matters because the low-frequency RoPE dims barely rotate inside a short calibration
    window (at 512 tokens the dims with periods >100k tokens sit at theta ~ 0, so only ``k_d``
    itself is observed), yet reach theta = O(1) rad during a long reasoning generation, at which
    point they pick up the partner component ``k_{d+h}`` that calibration never saw.

    Returns an array shaped like ``x`` where both channels of every pair hold the pair norm.

    Assumes the half-rotated (non-interleaved) RoPE layout that the builder emits
    (``rotary_interleaved=0``), where the partner of channel ``d`` is ``d + head_size/2``. For
    an interleaved model the pairing is wrong, but since ``||(a, b)|| >= |a|`` the result is
    still an upper bound on ``|x|``, so scales stay conservative (coarser, never clipping).
    """
    if head_size % 2 != 0:
        raise ValueError(f"RoPE pair envelope requires an even head_size, got {head_size}.")
    if x.ndim != 2 or x.shape[1] != num_kv_heads * head_size:
        raise ValueError(
            f"Expected x with shape [tokens, {num_kv_heads * head_size}], got {x.shape}."
        )
    half = head_size // 2
    pairs = x.reshape(x.shape[0], num_kv_heads, head_size)
    norm = np.sqrt(pairs[:, :, :half].astype(np.float32) ** 2 + pairs[:, :, half:].astype(np.float32) ** 2)
    return np.concatenate([norm, norm], axis=-1).reshape(x.shape[0], -1)


def _tokenize_corpus(
    tokenizer, num_seqs: int, target_seq: int, corpus: list[str] | None = None
) -> list[np.ndarray]:
    """Build ``num_seqs`` calibration sequences of length ``target_seq`` tokens.

    Concatenates the corpus into one long token stream and slices non-overlapping windows so
    every window covers positions 0..target_seq-1 (matching the eval context length), exercising
    the full post-RoPE position range rather than only the first few dozen positions.

    ``corpus`` overrides the built-in :data:`CORPUS` with a user-supplied list of passages, e.g.
    text drawn from the target domain. Falls back to :data:`CORPUS` when ``None`` or empty.

    When the corpus is shorter than ``num_seqs * target_seq`` tokens the passage order is rotated
    on every repeat instead of replaying the identical token stream: byte-identical windows would
    otherwise contribute duplicate samples that skew the percentile/MSE thresholds (and trigger
    the model's repetition-induction behaviour, which is not representative of real traffic).
    """
    if num_seqs <= 0:
        raise ValueError(f"num_seqs must be positive, got {num_seqs}.")
    if target_seq <= 0:
        raise ValueError(f"target_seq must be positive, got {target_seq}.")

    passages = list(corpus) if corpus else list(CORPUS)
    needed = num_seqs * target_seq
    ids: list[int] = []
    repeat = 0
    while len(ids) < needed:
        offset = repeat % len(passages)
        encoded = tokenizer.encode("\n\n".join(passages[offset:] + passages[:offset]))
        if not encoded:
            raise ValueError("Tokenizer produced no token IDs for the calibration corpus.")
        if repeat == 0 and len(encoded) < needed:
            logger.warning(
                "Calibration corpus holds %d tokens but %d are needed; passages will be reused in "
                "rotated order. Pass a larger corpus (--corpus-file) for a better estimate.",
                len(encoded),
                needed,
            )
        ids.extend(encoded)
        repeat += 1
    seqs = []
    for s in range(num_seqs):
        window = ids[s * target_seq : (s + 1) * target_seq]
        if len(window) < target_seq:
            break
        seqs.append(np.asarray(window, dtype=np.int64).reshape(1, target_seq))
    return seqs


def _detect_kv_shape(sess, model_path: str) -> tuple[int, int]:
    """Infer ``(num_kv_heads, head_size)`` for the baseline model.

    The builder emits ``past_key_values.*`` as ``[batch, num_kv_heads, past_seq_len, head_size]``,
    but the last dim is symbolic (``kv_cache_dim``) on builds that support KV quantization, so
    fall back to ``genai_config.json`` next to the model for whatever is not concrete.
    """
    num_kv_heads = head_size = None
    paged = any(meta.name == "cumulative_sequence_lengths" for meta in sess.get_inputs())
    for meta in sess.get_inputs():
        # Only the attention cache carries the [batch, num_kv_heads, past_seq_len, head_size]
        # layout. Hybrid models also expose `past_key_values.<layer>.conv_state`
        # and `.recurrent_state` inputs, which are 4-D/5-D linear-attention state buffers with a
        # completely different meaning, so match on the `.key`/`.value` suffix rather than on the
        # `past_key_values.` prefix alone.
        if not (
            (meta.name.startswith("past_key_values.") and meta.name.endswith((".key", ".value")))
            or (paged and meta.name.startswith(("past_keys_", "past_values_")))
        ):
            continue
        shape = meta.shape
        if len(shape) == 4:
            head_axis = 2 if paged else 1
            if isinstance(shape[head_axis], int):
                num_kv_heads = shape[head_axis]
            if isinstance(shape[3], int):
                head_size = shape[3]
        break

    if num_kv_heads is None or head_size is None:
        config_path = Path(model_path).parent / "genai_config.json"
        if config_path.is_file():
            with open(config_path, encoding="utf-8") as file:
                decoder = json.load(file).get("model", {}).get("decoder", {})
            num_kv_heads = num_kv_heads if num_kv_heads is not None else decoder.get("num_key_value_heads")
            head_size = head_size if head_size is not None else decoder.get("head_size")

    if num_kv_heads is None or head_size is None:
        raise ValueError(
            "Could not infer num_kv_heads/head_size from the model's past_key_values.* inputs or "
            f"from a genai_config.json next to {model_path}; pass them explicitly."
        )
    logger.info("KV geometry: num_kv_heads=%d head_size=%d", num_kv_heads, head_size)
    return int(num_kv_heads), int(head_size)


def _subsample(x: np.ndarray, budget: int) -> np.ndarray:
    """Return at most ``budget`` rows of ``x``, evenly spread over the full row range.

    Rows are token positions, so taking a prefix would bias the threshold towards early
    positions -- exactly where RoPE has barely rotated. Striding keeps the sample
    representative of the whole calibration window while bounding memory.
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}.")
    if budget >= x.shape[0]:
        return x
    return x[np.linspace(0, x.shape[0] - 1, budget).astype(np.int64)]


def _mse_threshold(
    samples: np.ndarray,
    amax: np.ndarray,
    qmax: float,
    qneg: float,
    qpos: float,
    num_candidates: int = 24,
) -> np.ndarray:
    """Per-channel clip threshold that minimizes the symmetric quantization MSE.

    Sweeps candidate thresholds in ``[0.2 * amax, amax]`` and keeps, per channel, the one whose
    round-trip ``dequant(quant(x))`` has the lowest mean squared error. This is the objective
    behind the ``mse`` calibrators in ONNX Runtime's quantization tools and in TensorRT Model
    Optimizer. Being a squared-error objective it is much less aggressive than ``percentile`` at
    discarding rare extreme values, so it is the safer choice when clipping a tail sample is
    costlier than losing resolution.
    """
    amax = amax.astype(np.float32)
    best_thr = amax.copy()
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    for ratio in np.linspace(0.2, 1.0, num_candidates, dtype=np.float32):
        thr = np.maximum(amax * ratio, 1e-6)
        scale = thr / qmax
        dequantized = np.clip(np.rint(samples / scale), qneg, qpos) * scale
        err = np.mean(np.square(dequantized - samples), axis=0, dtype=np.float64).astype(np.float32)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_thr = np.where(better, thr, best_thr)
    return best_thr


def _numpy_dtype(ort_type: str) -> np.dtype:
    """Map ORT types to NumPy storage; BF16 uses uint16 bits for I/O binding."""
    dtypes = {
        "tensor(float)": np.dtype(np.float32),
        "tensor(float16)": np.dtype(np.float16),
        "tensor(bfloat16)": np.dtype(np.uint16),
        "tensor(int32)": np.dtype(np.int32),
        "tensor(int64)": np.dtype(np.int64),
    }
    try:
        return dtypes[ort_type]
    except KeyError as error:
        raise ValueError(f"Unsupported calibration model input type '{ort_type}'.") from error


def is_kv_cache_input(name):
    return name.startswith(("past_keys_", "past_values_")) or (
        name.startswith("past_key_values.") and name.endswith((".key", ".value"))
    )


def _session_cuda_device_id(session) -> int:
    """CUDA device ordinal the session's CUDA execution provider runs on (0 when not configured)."""
    try:
        options = session.get_provider_options() or {}
    except Exception:  # sessions without provider option introspection
        options = {}
    for provider, provider_options in options.items():
        device_id = str(provider_options.get("device_id", "")) if isinstance(provider_options, dict) else ""
        if "CUDA" in provider and device_id.isdigit():
            return int(device_id)
    return 0


def _usable_torch_cuda(device_id: int):
    """Returns ``torch`` only when it can allocate and run a kernel on CUDA device ``device_id``.

    A torch import alone does not prove the wheel has CUDA support, sees the same device, or ships
    kernels for its architecture; callers fall back to ONNX Runtime device buffers otherwise.
    """
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
            return None
        probe = torch.ones(1, device=f"cuda:{device_id}")
        probe.add_(1)
        if float(probe.item()) != 2.0:
            return None
    except Exception as exc:  # e.g. no kernel image for this GPU architecture
        logger.debug("PyTorch cannot run on cuda:%d, using ONNX Runtime device buffers: %s", device_id, exc)
        return None
    return torch


def run_calibration_batch(session, output_names, feeds):
    """Capture floating caches while preserving BF16 bits and paged GPU aliases."""
    input_types = {meta.name: meta.type for meta in session.get_inputs()}
    paged = "cumulative_sequence_lengths" in input_types
    if not paged and "tensor(bfloat16)" not in input_types.values():
        return session.run(output_names, feeds)
    arrays = {name: np.ascontiguousarray(values) for name, values in feeds.items()}
    binding = session.io_binding()
    cache_buffers = {}
    cache_device = (
        "cuda"
        if paged and any("CUDA" in p for p in session.get_providers())
        else "cpu"
    )
    device_id = _session_cuda_device_id(session) if cache_device == "cuda" else 0
    torch_mod = _usable_torch_cuda(device_id) if cache_device == "cuda" else None
    ort = (
        importlib.import_module("onnxruntime")
        if torch_mod is None and (paged or (cache_device == "cuda" and "tensor(bfloat16)" in input_types.values()))
        else None
    )
    for name, values in arrays.items():
        if paged and is_kv_cache_input(name):
            dtype = 16 if input_types[name] == "tensor(bfloat16)" else values.dtype
            if torch_mod is not None:
                t_gpu = torch_mod.from_numpy(values).to(f"cuda:{device_id}")
                cache_buffers[name] = t_gpu
                binding.bind_input(name, "cuda", device_id, dtype, values.shape, t_gpu.data_ptr())
            else:
                buffer = ort.OrtValue.ortvalue_from_numpy(values, cache_device, device_id)
                cache_buffers[name] = buffer
                binding.bind_input(name, cache_device, device_id, dtype, values.shape, buffer.data_ptr())
        elif input_types[name] == "tensor(bfloat16)":
            if torch_mod is not None:
                t_gpu = torch_mod.from_numpy(values).to(f"cuda:{device_id}")
                cache_buffers[name] = t_gpu
                binding.bind_input(name, "cuda", device_id, 16, values.shape, t_gpu.data_ptr())
            elif cache_device == "cpu":
                binding.bind_input(name, "cpu", 0, 16, values.shape, values.ctypes.data)
            else:
                buffer = ort.OrtValue.ortvalue_from_numpy(values, cache_device, device_id)
                cache_buffers[name] = buffer
                binding.bind_input(name, cache_device, device_id, 16, values.shape, buffer.data_ptr())
        else:
            binding.bind_cpu_input(name, values)
    output_aliases = {}
    for name in output_names:
        input_name = name.replace("present_keys_", "past_keys_", 1).replace("present_values_", "past_values_", 1)
        if name.startswith("present."):
            input_name = "past_key_values." + name.removeprefix("present.")
        if input_name in cache_buffers:
            buffer = cache_buffers[input_name]
            dtype = 16 if input_types[input_name] == "tensor(bfloat16)" else arrays[input_name].dtype
            binding.bind_output(name, cache_device, device_id, dtype, arrays[input_name].shape, buffer.data_ptr())
            output_aliases[name] = buffer
        else:
            binding.bind_output(name, "cpu")
    session.run_with_iobinding(binding)
    if torch_mod is not None:
        torch_mod.cuda.synchronize(device_id)
    else:
        binding.synchronize_outputs()
    outputs = []
    for name, output in zip(output_names, binding.get_outputs(), strict=True):
        if name in output_aliases:
            buf_obj = output_aliases[name]
            values = buf_obj.cpu().numpy() if torch_mod is not None else buf_obj.numpy()
            outputs.append((values.astype(np.uint32) << 16).view(np.float32) if output.data_type() == "tensor(bfloat16)" else values)
        elif output.data_type() == "tensor(bfloat16)":
            shape = output.shape()
            storage = (ctypes.c_uint16 * int(np.prod(shape))).from_address(output.data_ptr())
            bits = np.ctypeslib.as_array(storage).reshape(shape).astype(np.uint32)
            outputs.append((bits << 16).view(np.float32))
        else:
            outputs.append(output.numpy())
    return outputs


def _package_bindings(model_path: str) -> dict:
    """Resolves decoder token-input names and the embedding component from the package's genai_config.json."""
    model_dir = Path(model_path).parent
    model_config: dict = {}
    config_path = model_dir / "genai_config.json"
    if config_path.is_file():
        model_config = json.loads(config_path.read_text(encoding="utf-8")).get("model", {})
    decoder_inputs = model_config.get("decoder", {}).get("inputs", {})
    embedding = model_config.get("embedding") or {}
    return {
        "input_ids": decoder_inputs.get("input_ids", "input_ids"),
        "inputs_embeds": decoder_inputs.get("inputs_embeds", "inputs_embeds"),
        "embedding_path": model_dir / embedding.get("filename", "embedding.onnx"),
        "embedding_input": embedding.get("inputs", {}).get("input_ids", "input_ids"),
        "embedding_output": embedding.get("outputs", {}).get("inputs_embeds", "inputs_embeds"),
    }


def _run_cpu_embedding(
    embed_sess, input_ids: np.ndarray, input_name: str = "input_ids", output_name: str = "inputs_embeds"
) -> np.ndarray:
    flat_ids = input_ids.astype(np.int64, copy=False)
    eb = embed_sess.io_binding()
    eb.bind_cpu_input(input_name, flat_ids)
    eb.bind_output(output_name, "cpu")
    embed_sess.run_with_iobinding(eb)
    emb_val = eb.get_outputs()[0]
    if emb_val.data_type() == "tensor(bfloat16)":
        shape = emb_val.shape()
        raw = (ctypes.c_uint16 * int(np.prod(shape))).from_address(emb_val.data_ptr())
        return np.ctypeslib.as_array(raw).reshape(shape).copy()
    return emb_val.numpy()


def make_paged_calibration_feeds(
    input_metas,
    input_ids,
    block_size=None,
    embed=None,
    *,
    input_ids_name="input_ids",
    inputs_embeds_name="inputs_embeds",
):
    """Allocate contiguous single-sequence prefill pages and their scheduler metadata.

    ``embed`` maps flat token ids to embeddings for decoders that take ``inputs_embeds``.
    """
    seq_len = input_ids.size
    feeds = {
        "cumulative_sequence_lengths": np.asarray([0, seq_len], dtype=np.int32),
        "past_sequence_lengths": np.asarray([0], dtype=np.int32),
    }
    if input_ids_name in input_metas:
        feeds[input_ids_name] = input_ids.reshape(-1).astype(_numpy_dtype(input_metas[input_ids_name].type), copy=False)
    elif inputs_embeds_name in input_metas:
        if embed is None:
            raise ValueError(f"Model requires '{inputs_embeds_name}' but no CPU embedding session was provided.")
        feeds[inputs_embeds_name] = embed(input_ids.reshape(-1))
    for name, meta in input_metas.items():
        if is_kv_cache_input(name):
            if len(meta.shape) != 4:
                raise ValueError(f"Paged calibration requires rank-4 attention caches, got {meta.shape}.")
            cache_shape = list(meta.shape[1:])
            if not isinstance(cache_shape[0], int):
                cache_shape[0] = block_size
            if any(type(dim) is not int or dim <= 0 for dim in cache_shape):
                raise ValueError(
                    "Paged calibration requires concrete cache block/head dimensions; configure symbolic "
                    f"block_size in genai_config.json engine.dynamic_batching.block_size, got {meta.shape}."
                )
            num_blocks = (seq_len + cache_shape[0] - 1) // cache_shape[0]
            feeds[name] = np.zeros((num_blocks, *cache_shape), dtype=_numpy_dtype(meta.type))
        elif name.startswith(("past_key_values.", "past.")):
            feeds[name] = np.zeros(
                tuple(1 if not isinstance(dim, int) else dim for dim in meta.shape),
                dtype=_numpy_dtype(meta.type),
            )
    if not any(
        name.startswith("past_keys_") or (name.startswith("past_key_values.") and name.endswith(".key"))
        for name in feeds
    ):
        raise ValueError("Paged calibration model has no key-cache inputs.")
    for name in ("block_table", "block_table_windowed"):
        if name in input_metas:
            feeds[name] = np.arange(num_blocks, dtype=_numpy_dtype(input_metas[name].type)).reshape(1, -1)
    if "attention_metadata" in input_metas:
        feeds["attention_metadata"] = np.asarray([seq_len, seq_len, 1], dtype=np.int32)
    if "logits_indices" in input_metas:
        feeds["logits_indices"] = np.asarray([seq_len - 1], dtype=_numpy_dtype(input_metas["logits_indices"].type))
    if "state_update_capture_count" in input_metas:
        feeds["state_update_capture_count"] = np.asarray([0], dtype=_numpy_dtype(input_metas["state_update_capture_count"].type))
    if "state_update_active" in input_metas:
        feeds["state_update_active"] = np.asarray([0], dtype=_numpy_dtype(input_metas["state_update_active"].type))
    if "state_update_pending_count" in input_metas:
        # No pending transitions: the deferred-commit inputs are then never read.
        feeds["state_update_pending_count"] = np.asarray(
            [0], dtype=_numpy_dtype(input_metas["state_update_pending_count"].type)
        )
        for name, meta in input_metas.items():
            if name.startswith("past_state_update."):
                feeds[name] = np.zeros(
                    tuple(1 if not isinstance(dim, int) else dim for dim in meta.shape),
                    dtype=_numpy_dtype(meta.type),
                )
    if "position_ids" in input_metas:
        meta = input_metas["position_ids"]
        positions = np.arange(seq_len, dtype=_numpy_dtype(meta.type))
        if len(meta.shape) == 2:
            position_axes = meta.shape[0]
            if type(position_axes) is not int or position_axes <= 0:
                raise ValueError("Rank-2 packed position_ids must have a concrete positive leading dimension.")
            positions = np.broadcast_to(positions, (position_axes, seq_len)).copy()
        elif len(meta.shape) != 1:
            raise ValueError(f"Unsupported packed position_ids shape {meta.shape}.")
        feeds["position_ids"] = positions
    if "tree_parent_ids" in input_metas:
        feeds["tree_parent_ids"] = np.full(seq_len, -2, dtype=np.int32)
    return feeds


def calibrate_kv_scales(
    model_path: str,
    tokenizer_path: str,
    out_json: str,
    quant_type: str = "int8_per_channel",
    method: str = "percentile",
    percentile: float = 99.99,
    target_seq: int = 512,
    num_seqs: int = 24,
    sample_budget: int = 12288,
    num_layers: int | None = None,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
    k_rotary_envelope: bool = True,
    corpus: list[str] | None = None,
) -> str:
    """Run the floating-KV baseline and write calibrated symmetric KV scales to ``out_json``.

    See :func:`_calibrate_kv_scales` for the parameters. Process-wide setup such as Windows CUDA DLL
    directories is scoped to this call.
    """
    with _windows_cuda_dll_directories(os.environ.get("ORT_CUDA_PLUGIN_PATH", "")):
        return _calibrate_kv_scales(
            model_path,
            tokenizer_path,
            out_json,
            quant_type=quant_type,
            method=method,
            percentile=percentile,
            target_seq=target_seq,
            num_seqs=num_seqs,
            sample_budget=sample_budget,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            k_rotary_envelope=k_rotary_envelope,
            corpus=corpus,
        )


def _calibrate_kv_scales(
    model_path: str,
    tokenizer_path: str,
    out_json: str,
    quant_type: str = "int8_per_channel",
    method: str = "percentile",
    percentile: float = 99.99,
    target_seq: int = 512,
    num_seqs: int = 24,
    sample_budget: int = 12288,
    num_layers: int | None = None,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
    k_rotary_envelope: bool = True,
    corpus: list[str] | None = None,
) -> str:
    """Run the floating-KV baseline and write calibrated symmetric KV scales to ``out_json``.

    ``num_layers``, ``num_kv_heads`` and ``head_size`` are auto-detected from the model when
    left as ``None``.

    ``corpus`` supplies a user-provided list of calibration passages instead of the built-in
    :data:`CORPUS`; pass domain-specific text to better match your target workload. Falls back
    to :data:`CORPUS` when ``None`` or empty.

    ``method`` selects the threshold objective: ``minmax`` (abs-max), ``percentile`` (a high
    quantile of ``|x|``) or ``mse`` (the clip point minimizing the round-trip quantization
    error, see :func:`_mse_threshold`; not available for FP8). ``percentile`` and ``mse`` buffer
    up to ``sample_budget`` token rows per layer, strided evenly across every calibration
    sequence so the estimate is not biased towards early positions. BF16 and FP32 cache outputs
    retain FP32 sample storage so finite values outside FP16 range remain calibratable.

    ``k_rotary_envelope`` calibrates the K threshold on the rotation-invariant pair norm
    (see :func:`_pair_envelope`) instead of the raw post-RoPE values. Without it, the K scales
    are only valid for positions inside the calibration window: measured on gpt-oss-20b, the
    worst channel overshoots its 512-token threshold by 25x at position 32k and the K
    quantization RMS error grows 11x (0.86% -> 9.32%), which shows up as a large accuracy loss
    on long chain-of-thought workloads. V is never rotated, so it always uses raw values.
    Set it to ``False`` only for models without rotary position embeddings.

    Returns the path to the written scale file.
    """
    import onnxruntime as ort  # noqa: PLC0415

    quant_type = quant_type.lower()
    valid_quant_types = {
        "int8_per_tensor",
        "int8_per_channel",
        "int4_per_tensor",
        "int4_per_channel",
        "fp8_per_tensor",
        "fp8_per_channel",
    }
    if quant_type not in valid_quant_types:
        raise ValueError(f"quant_type must be one of {sorted(valid_quant_types)}, got '{quant_type}'.")
    if method not in {"minmax", "percentile", "mse"}:
        raise ValueError(f"Unknown method={method!r} (minmax|percentile|mse)")
    if method == "percentile" and not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile}.")
    if sample_budget <= 0:
        raise ValueError(f"sample_budget must be positive, got {sample_budget}.")
    qmax = _get_quant_type_max(quant_type)
    per_channel = quant_type.endswith("per_channel")
    is_fp8 = quant_type.startswith("fp8")
    if method == "mse" and is_fp8:
        raise ValueError("method='mse' models integer rounding and cannot be used with FP8 quant types.")
    # Full-range signed int: the quantizer clamps to [-qmax, qmax-1] (kInt8 [-128,127], kInt4 [-8,7]).
    qneg, qpos = (-qmax, qmax) if is_fp8 else (-qmax, qmax - 1.0)

    tokenizer_file = Path(tokenizer_path) / "tokenizer.json"
    try:
        import transformers  # noqa: PLC0415

        tokenizer = (
            transformers.PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))
            if tokenizer_file.is_file()
            else transformers.AutoTokenizer.from_pretrained(tokenizer_path)
        )
    except ImportError:
        import onnxruntime_genai as og  # noqa: PLC0415

        _og_tok_dir = str(tokenizer_path) if (Path(tokenizer_path) / "genai_config.json").is_file() else str(Path(model_path).parent)
        _raw_tok = og.Tokenizer(_og_tok_dir)

        class _TokAdapter:
            @staticmethod
            def encode(text: str) -> list[int]:
                return [int(x) for x in _raw_tok.encode(text)]

        tokenizer = _TokAdapter()

    # Keep non-prepacked MatMulNBits nodes on the same fpA_intB kernel family as prepacked nodes.
    os.environ.setdefault("ORT_FPA_INTB_GEMM", "1")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    available_providers = getattr(ort, "get_available_providers", lambda: [])()
    is_real_ort = getattr(ort.get_available_providers, "__module__", "").startswith("onnxruntime")
    plugin_dll = os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    allow_cuda_plugin = bool(plugin_dll and os.path.isfile(plugin_dll)) and (
        "CUDAExecutionProvider" in available_providers or not available_providers or is_real_ort
    )
    if allow_cuda_plugin:
        try:
            ort.register_execution_provider_library("CUDAExecutionProvider", plugin_dll)
        except Exception as exc:
            if "already registered" not in str(exc):
                raise
    ep_devices = (
        [d for d in getattr(ort, "get_ep_devices", lambda: [])() if d.ep_name == "CUDAExecutionProvider"]
        if (allow_cuda_plugin or "CUDAExecutionProvider" in available_providers)
        else []
    )
    use_cuda = bool(ep_devices) or ("CUDAExecutionProvider" in available_providers)
    if not use_cuda:
        def _model_targets_mlx(path: str) -> bool:
            config_path = os.path.join(os.path.dirname(os.path.abspath(path)), "genai_config.json")
            if not os.path.isfile(config_path):
                return False
            try:
                with open(config_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
            except Exception:
                return False
            model_cfg = cfg.get("model", {})
            provider_lists = (
                model_cfg.get("decoder", {}).get("session_options", {}).get("provider_options", []),
                model_cfg.get("session_options", {}).get("provider_options", []),
            )
            return any(
                isinstance(entry, dict) and any(k.lower() in {"mlx", "mlxexecutionprovider"} for k in entry)
                for providers in provider_lists
                for entry in providers
            )

        mlx_plugin = os.environ.get("ORT_MLX_PLUGIN_PATH", "") or os.environ.get("ONNXRUNTIME_MLX_EP_LIB", "")
        if not mlx_plugin and is_real_ort and (
            "MLXExecutionProvider" in available_providers or _model_targets_mlx(model_path)
        ):
            try:
                mlx_plugin = importlib.import_module("onnxruntime_ep_mlx").library_path()
            except Exception:
                mlx_plugin = ""
        allow_mlx_plugin = bool(mlx_plugin and os.path.isfile(mlx_plugin)) and (
            "MLXExecutionProvider" in available_providers or not available_providers or is_real_ort
        )
        if allow_mlx_plugin:
            try:
                ort.register_execution_provider_library("MLXExecutionProvider", mlx_plugin)
            except Exception as exc:
                if "already registered" not in str(exc):
                    raise
        ep_devices = (
            [d for d in getattr(ort, "get_ep_devices", list)() if d.ep_name == "MLXExecutionProvider"]
            if (allow_mlx_plugin or "MLXExecutionProvider" in available_providers)
            else []
        )
    if use_cuda and hasattr(so, "add_session_config_entry"):
        so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
        so.add_session_config_entry("session.use_external_initializer_file_buffers_directly", "1")
        so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
    if ep_devices:
        # One device, so cache buffers live on the same device ordinal (0) the session runs on.
        so.add_provider_for_devices(ep_devices[:1], {})
        sess = ort.InferenceSession(model_path, sess_options=so)
    else:
        providers = [
            provider
            for provider in ("CUDAExecutionProvider", "MLXExecutionProvider", "CPUExecutionProvider")
            if provider in available_providers
        ]
        if not providers:
            raise RuntimeError(
                "Neither CUDAExecutionProvider, MLXExecutionProvider, nor CPUExecutionProvider is available in this "
                f"onnxruntime install (available: {available_providers})."
            )
        sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)

    if num_kv_heads is None or head_size is None:
        detected_heads, detected_head_size = _detect_kv_shape(sess, model_path)
        num_kv_heads = detected_heads if num_kv_heads is None else num_kv_heads
        head_size = detected_head_size if head_size is None else head_size
    if num_kv_heads <= 0 or head_size <= 0:
        raise ValueError(f"num_kv_heads and head_size must be positive, got {num_kv_heads} and {head_size}.")
    if k_rotary_envelope and head_size % 2 != 0:
        raise ValueError(f"k_rotary_envelope requires an even head_size, got {head_size}.")

    input_metas = {meta.name: meta for meta in sess.get_inputs()}
    paged = "cumulative_sequence_lengths" in input_metas
    paged_block_size = None
    if paged:
        config_path = Path(model_path).parent / "genai_config.json"
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as file:
                paged_block_size = json.load(file).get("engine", {}).get("dynamic_batching", {}).get("block_size")
    output_names = [o.name for o in sess.get_outputs()]
    present_keys = {
        int(name.split(".")[1]): name
        for name in output_names
        if name.startswith("present.") and name.endswith(".key") and name.split(".")[1].isdigit()
    }
    present_values = {
        int(name.split(".")[1]): name
        for name in output_names
        if name.startswith("present.") and name.endswith(".value") and name.split(".")[1].isdigit()
    }
    if paged:
        present_keys.update(
            (int(name.removeprefix("present_keys_")), name)
            for name in output_names
            if name.startswith("present_keys_") and name.removeprefix("present_keys_").isdigit()
        )
        present_values.update(
            (int(name.removeprefix("present_values_")), name)
            for name in output_names
            if name.startswith("present_values_") and name.removeprefix("present_values_").isdigit()
        )
    if num_layers is None:
        num_layers = len(present_keys)
    if num_layers <= 0:
        raise ValueError("Model has no present.*.key outputs; cannot calibrate KV scales.")
    # Hybrid attention models interleave full-attention and linear-attention layers, so only a
    # subset of layers owns a KV cache and the `present.<layer>.key` indices are sparse (e.g.
    # some models emit layers 3, 7, 11, ... 39). Calibrate whichever layers are present, in
    # ascending layer order, instead of demanding a contiguous 0..N-1 range.
    layer_ids = sorted(present_keys.keys() & present_values.keys())
    unpaired = sorted(present_keys.keys() ^ present_values.keys())
    if unpaired:
        raise ValueError(
            f"Every present.<layer>.key needs a matching present.<layer>.value; unpaired layers={unpaired}."
        )
    if len(layer_ids) < num_layers:
        raise ValueError(
            f"Requested num_layers={num_layers} but the model only exposes {len(layer_ids)} "
            f"KV-cache layers (present.<layer>.key/value ids={layer_ids})."
        )
    layer_ids = layer_ids[:num_layers]
    read_names = [present_keys[i] for i in layer_ids] + [present_values[i] for i in layer_ids]
    channels = num_kv_heads * head_size

    bindings = _package_bindings(model_path)
    ids_name, embeds_name = bindings["input_ids"], bindings["inputs_embeds"]
    embed_sess = None
    embed = None
    if ids_name not in input_metas and embeds_name in input_metas:
        embed_path = bindings["embedding_path"]
        if not embed_path.is_file():
            raise ValueError(f"Calibration model expects '{embeds_name}' but '{embed_path}' was not found.")
        embed_sess = ort.InferenceSession(str(embed_path), providers=["CPUExecutionProvider"])
        embed = functools.partial(
            _run_cpu_embedding,
            embed_sess,
            input_name=bindings["embedding_input"],
            output_name=bindings["embedding_output"],
        )

    token_input = embeds_name if embed_sess is not None else ids_name
    required_inputs = (token_input, "block_table", "past_sequence_lengths") if paged else (token_input, "attention_mask")
    for required_name in required_inputs:
        if required_name not in input_metas:
            raise ValueError(f"Calibration model is missing required input '{required_name}'.")
    past_metas = [
        meta for meta in input_metas.values()
        if meta.name.startswith(("past_key_values.", "past.")) or (paged and meta.name.startswith(("past_keys_", "past_values_")))
    ]
    supported_inputs = {ids_name, embeds_name, "attention_mask", "position_ids", *(meta.name for meta in past_metas)}
    if paged:
        supported_inputs.update({
            "block_table", "block_table_windowed", "cumulative_sequence_lengths", "past_sequence_lengths",
            "attention_metadata", "logits_indices", "state_update_capture_count", "state_update_active",
            "state_update_pending_count", "tree_parent_ids",
            *(name for name in input_metas if name.startswith("past_state_update.")),
        })
    rope_context_input = sess.get_modelmeta().custom_metadata_map.get("com.microsoft.genai.rope_context_length_input")
    if rope_context_input is not None:
        rope_context_meta = input_metas.get(rope_context_input)
        if rope_context_meta is None or rope_context_meta.type != "tensor(int64)" or rope_context_meta.shape != []:
            raise ValueError("LongRoPE context metadata must name an int64 scalar input.")
        supported_inputs.add(rope_context_input)
    unsupported_inputs = sorted(input_metas.keys() - supported_inputs)
    if unsupported_inputs:
        raise ValueError(f"Calibration model has unsupported required inputs: {unsupported_inputs}.")

    seqs = _tokenize_corpus(tokenizer, num_seqs, target_seq, corpus)
    logger.info(
        "KV calibration: %d sequences x %d tokens (quant=%s method=%s qmax=%g)",
        len(seqs),
        target_seq,
        quant_type,
        method,
        qmax,
    )

    k_amax = np.zeros((num_layers, channels), dtype=np.float32)
    v_amax = np.zeros((num_layers, channels), dtype=np.float32)
    need_samples = method in {"percentile", "mse"}
    per_seq_budget = max(1, sample_budget // max(1, len(seqs)))
    sample_dtype = np.float32 if any(
        getattr(meta, "type", None) in {"tensor(bfloat16)", "tensor(float)"}
        for meta in sess.get_outputs() if meta.name in read_names
    ) else np.float16
    k_buf = [[] for _ in range(num_layers)] if need_samples else None
    v_buf = [[] for _ in range(num_layers)] if need_samples else None

    try:
        for pi, input_ids in enumerate(seqs):
            seq_len = input_ids.shape[1]
            if paged:
                feeds = make_paged_calibration_feeds(
                    input_metas,
                    input_ids,
                    paged_block_size,
                    embed,
                    input_ids_name=ids_name,
                    inputs_embeds_name=embeds_name,
                )
            else:
                feeds = {
                    "attention_mask": np.ones(
                        (1, seq_len), dtype=_numpy_dtype(input_metas["attention_mask"].type)
                    ),
                }
                if embed is not None:
                    feeds[token_input] = embed(input_ids)
                else:
                    feeds[token_input] = input_ids.astype(_numpy_dtype(input_metas[token_input].type), copy=False)
            if rope_context_input is not None:
                feeds[rope_context_input] = np.asarray(seq_len, dtype=np.int64)
            if "position_ids" in input_metas and not paged:
                position_meta = input_metas["position_ids"]
                position_ids = np.arange(seq_len, dtype=_numpy_dtype(position_meta.type)).reshape(1, seq_len)
                if len(position_meta.shape) == 3:
                    position_axes = position_meta.shape[0]
                    if not isinstance(position_axes, int):
                        raise ValueError("Rank-3 position_ids must have a concrete leading dimension.")
                    position_ids = np.broadcast_to(position_ids, (position_axes, 1, seq_len)).copy()
                elif len(position_meta.shape) != 2:
                    raise ValueError(f"Unsupported position_ids shape {position_meta.shape}.")
                feeds["position_ids"] = position_ids
            for meta in past_metas:
                if paged:
                    continue
                if meta.name.endswith((".key", ".value")):
                    # Empty attention cache: prefill starts from zero past tokens.
                    feeds[meta.name] = np.zeros(
                        (1, num_kv_heads, 0, head_size), dtype=_numpy_dtype(meta.type)
                    )
                else:
                    # Linear-attention conv/recurrent state buffers on hybrid models. These are
                    # fixed-size (not sequence-growing), so allocate the declared shape with the
                    # symbolic batch dimension resolved to 1 and zero-initialize them, which is the
                    # correct "no history" state for the start of a sequence.
                    feeds[meta.name] = np.zeros(
                        tuple(1 if not isinstance(dim, int) else dim for dim in meta.shape),
                        dtype=_numpy_dtype(meta.type),
                    )
            outputs = run_calibration_batch(sess, read_names, feeds)

            for i in range(num_layers):
                if paged:
                    k = outputs[i].astype(np.float32).reshape(-1, channels)[:seq_len]
                    v = outputs[num_layers + i].astype(np.float32).reshape(-1, channels)[:seq_len]
                else:
                    k = outputs[i].astype(np.float32).reshape(num_kv_heads, seq_len, head_size)
                    v = outputs[num_layers + i].astype(np.float32).reshape(num_kv_heads, seq_len, head_size)
                    k = np.transpose(k, (1, 0, 2)).reshape(seq_len, channels)
                    v = np.transpose(v, (1, 0, 2)).reshape(seq_len, channels)
                if k_rotary_envelope:
                    k = _pair_envelope(k, num_kv_heads, head_size)
                k_amax[i] = np.maximum(k_amax[i], np.abs(k).max(axis=0))
                v_amax[i] = np.maximum(v_amax[i], np.abs(v).max(axis=0))
                if need_samples:
                    k_buf[i].append(_subsample(k, per_seq_budget).astype(sample_dtype))
                    v_buf[i].append(_subsample(v, per_seq_budget).astype(sample_dtype))
            logger.info("[%d/%d] seq_len=%d k_amax<L0>=%.4f v_amax<L0>=%.4f", pi + 1, len(seqs), seq_len, k_amax[0].max(), v_amax[0].max())
    finally:
        del sess, embed_sess, embed
        if use_cuda:
            try:
                _torch = importlib.import_module("torch")
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except ImportError as exc:
                logger.debug("Skipping CUDA cache cleanup because PyTorch is unavailable: %s", exc)

    # A NaN/Inf anywhere in the captured KV poisons the whole channel's threshold, so fail loudly
    # instead of writing unusable scales (the abs-max reduction propagates non-finite values).
    if not np.isfinite(k_amax).all() or not np.isfinite(v_amax).all():
        raise ValueError(
            "Baseline model produced non-finite present.*.key/value values; cannot calibrate KV scales."
        )

    k_thr = k_amax.copy()
    v_thr = v_amax.copy()
    if need_samples:
        for i in range(num_layers):
            ks = np.concatenate(k_buf[i], axis=0).astype(np.float32)
            vs = np.concatenate(v_buf[i], axis=0).astype(np.float32)
            if not np.isfinite(ks).all() or not np.isfinite(vs).all():
                raise ValueError("Calibration sample buffers contain non-finite cache values.")
            if method == "percentile":
                k_thr[i] = np.percentile(np.abs(ks), percentile, axis=0)
                v_thr[i] = np.percentile(np.abs(vs), percentile, axis=0)
            else:
                k_thr[i] = _mse_threshold(ks, k_amax[i], qmax, qneg, qpos)
                v_thr[i] = _mse_threshold(vs, v_amax[i], qmax, qneg, qpos)

    # Fraction of channels whose observed abs-max exceeds the calibrated threshold, i.e. the
    # channels where `percentile`/`mse` chose to clip the tail. Not the fraction of clipped values.
    k_clipped_channels = float(np.mean(k_amax > k_thr * 1.0001))
    v_clipped_channels = float(np.mean(v_amax > v_thr * 1.0001))

    if not per_channel:
        k_thr = k_thr.max(axis=1, keepdims=True)
        v_thr = v_thr.max(axis=1, keepdims=True)

    k_scales = np.maximum(k_thr, 1e-6) / qmax
    v_scales = np.maximum(v_thr, 1e-6) / qmax

    out_json = os.path.abspath(out_json)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as file:
        json.dump(
            {
                "scales": {"k_scales": k_scales.tolist(), "v_scales": v_scales.tolist()},
                "qmax": qmax,
                # Which model layers the scales belong to, in the same order as the arrays above.
                # Contiguous for dense models; sparse for hybrid attention models.
                "layer_ids": layer_ids,
            },
            file,
            allow_nan=False,
        )

    logger.info(
        "Wrote %s (quant=%s, per_channel=%s, k_rotary_envelope=%s). "
        "k clipped channels=%.3f v clipped channels=%.3f k_scale[%.6f,%.6f] v_scale[%.6f,%.6f]",
        out_json,
        quant_type,
        per_channel,
        k_rotary_envelope,
        k_clipped_channels,
        v_clipped_channels,
        float(k_scales.min()),
        float(k_scales.max()),
        float(v_scales.min()),
        float(v_scales.max()),
    )
    return out_json


def _load_corpus_file(path: str) -> list[str]:
    """Load user calibration passages from ``path``.

    A ``.json`` file is parsed as a JSON array of strings; any other extension is treated as
    plain text whose passages are separated by blank lines. Returns the non-empty passages.
    """
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        loaded = json.loads(text)
        if not isinstance(loaded, list) or not all(isinstance(passage, str) for passage in loaded):
            raise ValueError(f"Corpus file '{path}' must contain a JSON array of strings.")
        passages = [passage.strip() for passage in loaded]
    else:
        passages = [block.strip() for block in text.split("\n\n")]
    passages = [p for p in passages if p]
    if not passages:
        raise ValueError(f"Corpus file '{path}' contains no passages.")
    return passages


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="Calibrate symmetric KV-cache scales from a floating-KV ONNX model.")
    p.add_argument("--model", required=True, help="Path to the FP16/BF16-KV baseline model.onnx (or its directory).")
    p.add_argument("--tokenizer", required=True, help="HF model id/path for the tokenizer.")
    p.add_argument("--out", required=True, help="Output scale JSON path.")
    p.add_argument("--quant-type", default="int8_per_channel")
    p.add_argument("--method", default="percentile", choices=["minmax", "percentile", "mse"])
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--target-seq", type=int, default=512)
    p.add_argument("--num-seqs", type=int, default=24)
    p.add_argument(
        "--sample-budget",
        type=int,
        default=12288,
        help="Token rows buffered per layer for method=percentile|mse (strided across all sequences).",
    )
    p.add_argument(
        "--corpus-file",
        default=None,
        help="Path to a user calibration corpus: a .json file with a JSON array of strings, or "
        "any other file treated as plain text with passages separated by blank lines. Defaults "
        "to the built-in corpus.",
    )
    p.add_argument("--num-layers", type=int, default=None, help="Auto-detected from the model if omitted.")
    p.add_argument("--num-kv-heads", type=int, default=None, help="Auto-detected from the model if omitted.")
    p.add_argument("--head-size", type=int, default=None, help="Auto-detected from the model if omitted.")
    p.add_argument(
        "--no-k-rotary-envelope",
        dest="k_rotary_envelope",
        action="store_false",
        help="Calibrate K on raw post-RoPE values (legacy; only valid near the calibration length).",
    )
    args = p.parse_args()

    model_path = args.model
    if os.path.isdir(model_path):
        model_path = os.path.join(model_path, "model.onnx")
    corpus = _load_corpus_file(args.corpus_file) if args.corpus_file else None
    calibrate_kv_scales(
        model_path=model_path,
        tokenizer_path=args.tokenizer,
        out_json=args.out,
        quant_type=args.quant_type,
        method=args.method,
        percentile=args.percentile,
        target_seq=args.target_seq,
        num_seqs=args.num_seqs,
        sample_budget=args.sample_budget,
        num_layers=args.num_layers,
        num_kv_heads=args.num_kv_heads,
        head_size=args.head_size,
        k_rotary_envelope=args.k_rotary_envelope,
        corpus=corpus,
    )


if __name__ == "__main__":
    _main()
