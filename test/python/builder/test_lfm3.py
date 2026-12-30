# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""Unit tests for the LFM3 model builder.

LFM3 adds to LFM2 sliding-window attention layers, RoPE per attention layer type (a zero-frequency tail
on the full-attention layers), a sigmoid output gate per head and sandwich norms. A tiny export must
match the PyTorch model through a prefill longer than the window and the decode steps after it; that
test needs transformers' LFM3 classes and an onnxruntime that runs CausalConvWithState. The other tests
need no LFM3 classes: they build from a stand-in config, and the graph tests from a stand-in module tree
with the module names of the checkpoints' remote code or of transformers' LFM3. Of those, only the KV cache tests, in onnxruntime_genai,
and the d1-2B causal test run their graphs, so they need that onnxruntime too.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import types

import numpy as np
import pytest
from _builder_test_utils import (
    BUILDERS_DIR,
    check_node_shapes,
    load_builder_module,
    ort_runs_bidirectional_group_query_attention,
    ort_runs_causal_conv_with_state,
)

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
if not hasattr(ort, "InferenceSession"):
    # _builder_test_utils puts an empty onnxruntime module in place when the package is missing.
    pytest.skip("onnxruntime is not installed", allow_module_level=True)

lfm2_module = load_builder_module("lfm2")
ir = lfm2_module.ir
LFM3Model = lfm2_module.LFM3Model

transformers = pytest.importorskip("transformers")

VOCAB_SIZE = 320
SLIDING_WINDOW = 4
LAYER_TYPES = ["conv", "full_attention", "conv", "sliding_attention"]
ROPE_PARAMETERS = {
    "full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
    "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
}


def _build_tiny_lfm3(tmp_path, full_attention_rope_type, **config_overrides):
    config = transformers.Lfm3Config(
        architectures=["Lfm3ForCausalLM"],
        vocab_size=VOCAB_SIZE,
        # The defaults index LFM3's 128k vocabulary.
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        layer_types=LAYER_TYPES,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=SLIDING_WINDOW,
        rope_parameters={
            **ROPE_PARAMETERS,
            # transformers' own "default" ignores partial_rotary_factor and rotates the whole head.
            "full_attention": {**ROPE_PARAMETERS["full_attention"], "rope_type": "proportional"},
        },
        norm_eps=1e-3,
        # Larger weights than the default 0.02, so a missing gate or norm moves the logits visibly.
        initializer_range=0.2,
        **config_overrides,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = transformers.Lfm3ForCausalLM(config).eval()

    # Only the export reads the spelling under test.
    builder_config = copy.deepcopy(config)
    builder_config.rope_parameters["full_attention"]["rope_type"] = full_attention_rope_type
    model = LFM3Model(builder_config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    return _session(tmp_path, model, "model"), model, hf_model


def _session(tmp_path, model, name):
    ir.save(model.model, tmp_path / f"{name}.onnx")
    return ort.InferenceSession(str(tmp_path / f"{name}.onnx"), providers=["CPUExecutionProvider"])


def _empty_past(session, model):
    """KV caches that hold no tokens and zero conv states for every past input of the session."""
    past = {}
    for graph_input in session.get_inputs():
        if graph_input.name.startswith("past_key_values"):
            # The sliding layer evicts from a buffer that holds the whole window from the first run.
            length = SLIDING_WINDOW if graph_input.shape[2] == "past_sliding_length" else 0
            past[graph_input.name] = np.zeros((1, model.num_kv_heads, length, model.head_size), np.float32)
        elif graph_input.name.endswith(".conv"):
            past[graph_input.name] = np.zeros((1, model.hidden_size, model.conv_L_cache - 1), np.float32)
    return past


@pytest.mark.skipif(
    not hasattr(transformers, "Lfm3ForCausalLM"), reason="transformers does not provide the LFM3 model classes"
)
@pytest.mark.skipif(
    not ort_runs_causal_conv_with_state(),
    reason="the installed onnxruntime cannot run com.microsoft:CausalConvWithState",
)
# The Hub checkpoints spell the zero-tail RoPE of the full-attention layers "default" with a
# partial_rotary_factor, transformers spells it "proportional"; the export must read both the same way.
@pytest.mark.parametrize("full_attention_rope_type", ["default", "proportional"])
# With these off, transformers sets the gate to None and the sandwich norms to Identity.
@pytest.mark.parametrize(
    "config_overrides",
    [{}, {"use_attention_gate": False}, {"use_sandwich_norm": False}],
    ids=["gate-sandwich", "no-gate", "no-sandwich"],
)
def test_lfm3_matches_pytorch_past_the_sliding_window(tmp_path, full_attention_rope_type, config_overrides):
    session, model, hf_model = _build_tiny_lfm3(tmp_path, full_attention_rope_type, **config_overrides)
    past = _empty_past(session, model)
    output_names = [output.name for output in session.get_outputs()]

    rng = np.random.default_rng(0)
    # Three times the window, so the sliding layer drops keys the full layer still attends to.
    tokens = rng.integers(1, 256, size=3 * SLIDING_WINDOW + 4).tolist()
    prompt, decode_tokens = tokens[:-4], tokens[-4:]
    with torch.no_grad():
        expected = hf_model(torch.tensor([tokens])).logits[0].numpy()

    chunks = [prompt] + [[token] for token in decode_tokens]
    length = 0
    for chunk in chunks:
        length += len(chunk)
        feeds = {"input_ids": np.array([chunk], np.int64), "attention_mask": np.ones((1, length), np.int64)}
        outputs = dict(zip(output_names, session.run(None, {**feeds, **past}), strict=True))
        past = {name: outputs["present." + name.split(".", 1)[1]] for name in past}
        np.testing.assert_allclose(
            outputs["logits"][0], expected[length - len(chunk) : length], rtol=0, atol=1e-4, err_msg=f"length {length}"
        )


def _stand_in_config(
    architecture="Lfm3ForCausalLM", layer_types=LAYER_TYPES, rope_parameters=ROPE_PARAMETERS, **overrides
):
    """The attributes of an LFM3 config.json that the builder reads, at a tiny size."""
    config = types.SimpleNamespace(
        architectures=[architecture],
        _name_or_path="LiquidAI/LFM3-1.7B",
        vocab_size=VOCAB_SIZE,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=len(layer_types),
        layer_types=list(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=SLIDING_WINDOW,
        rope_parameters=rope_parameters,
        norm_eps=1e-3,
        conv_L_cache=3,
        tie_word_embeddings=False,
    )
    if architecture == "D1Model":
        # From d1-2B's config.json; the builder reads them only for D1Model.
        vars(config).update(model_type="lfm3_vl", d1_attention="set")
    vars(config).update(overrides)
    return config


class Lfm3DecoderLayer(torch.nn.Module):
    """A layer with the module names of the checkpoints' remote code, or of transformers' LFM3, which names the
    gate g_proj, sets it to None without use_attention_gate and the sandwich norms to Identity without
    use_sandwich_norm. The builder finds layers by this class name's suffix and reads their weights by attribute
    name, without running them."""

    def __init__(self, config, layer_type, use_sandwich_norm, transformers_layout=False, use_attention_gate=True):
        super().__init__()
        hidden, intermediate = config.hidden_size, config.intermediate_size
        heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        if layer_type == "conv":
            self.conv = torch.nn.Module()
            self.conv.in_proj = torch.nn.Linear(hidden, 3 * hidden, bias=False)
            self.conv.conv = torch.nn.Conv1d(hidden, hidden, config.conv_L_cache, groups=hidden, bias=False)
            self.conv.out_proj = torch.nn.Linear(hidden, hidden, bias=False)
        else:
            self.self_attn = torch.nn.Module()
            self.self_attn.q_proj = torch.nn.Linear(hidden, heads * head_dim, bias=False)
            self.self_attn.k_proj = torch.nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.self_attn.v_proj = torch.nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.self_attn.o_proj = torch.nn.Linear(heads * head_dim, hidden, bias=False)
            gate = torch.nn.Linear(hidden, heads, bias=False) if use_attention_gate else None
            setattr(self.self_attn, "g_proj" if transformers_layout else "gate_proj", gate)
            self.self_attn.q_norm = torch.nn.RMSNorm(head_dim)
            self.self_attn.k_norm = torch.nn.RMSNorm(head_dim)
        self.feed_forward = torch.nn.Module()
        self.feed_forward.w1 = torch.nn.Linear(hidden, intermediate, bias=False)
        self.feed_forward.w3 = torch.nn.Linear(hidden, intermediate, bias=False)
        self.feed_forward.w2 = torch.nn.Linear(intermediate, hidden, bias=False)
        self.operator_norm = torch.nn.RMSNorm(hidden)
        self.ffn_norm = torch.nn.RMSNorm(hidden)
        if use_sandwich_norm:
            self.post_operator_norm = torch.nn.RMSNorm(hidden)
            self.post_ffn_norm = torch.nn.RMSNorm(hidden)
        elif transformers_layout:
            self.post_operator_norm = torch.nn.Identity()
            self.post_ffn_norm = torch.nn.Identity()


def _stand_in_lfm3(config, use_sandwich_norm, **layer_kwargs):
    hf_model = torch.nn.Module()
    hf_model.model = torch.nn.Module()
    hf_model.model.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    hf_model.model.layers = torch.nn.ModuleList(
        Lfm3DecoderLayer(config, layer_type, use_sandwich_norm, **layer_kwargs) for layer_type in config.layer_types
    )
    hf_model.model.embedding_norm = torch.nn.RMSNorm(config.hidden_size)
    hf_model.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    return hf_model


def _build_stand_in_lfm3(ep, io_dtype, extra_options, use_sandwich_norm=True, **layer_kwargs):
    config = _stand_in_config()
    model = LFM3Model(config, io_dtype, io_dtype, ep, None, extra_options)
    model.load_weights = lambda input_path: _stand_in_lfm3(config, use_sandwich_norm, **layer_kwargs)
    model.make_model("")
    return model


def _nested_stand_in(config):
    """The module tree of a VL checkpoint, with the decoder under model.language_model."""
    text_model = _stand_in_lfm3(config, use_sandwich_norm=True)
    hf_model = torch.nn.Module()
    hf_model.model = torch.nn.Module()
    hf_model.model.language_model = text_model.model
    hf_model.lm_head = text_model.lm_head
    return hf_model


def build_stand_in_d1(config, ep="cpu", io_dtype=ir.DataType.FLOAT, cache_dir=None):
    """An export of random seeded weights, the same for every architecture. Its RMSNorm weights are not all ones,
    so a norm the builder drops moves the logits, and its LM head spreads the logits, so errors are visible."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = _nested_stand_in(config)
        for module in hf_model.modules():
            if isinstance(module, torch.nn.RMSNorm):
                torch.nn.init.normal_(module.weight, mean=1.0, std=0.1)
        torch.nn.init.normal_(hf_model.lm_head.weight, std=0.1)
    model = LFM3Model(config, io_dtype, io_dtype, ep, cache_dir, {})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    return model


@pytest.mark.parametrize("use_sandwich_norm", [True, False])
@pytest.mark.parametrize(
    "transformers_layout,use_attention_gate",
    [(False, True), (True, True), (True, False)],
    ids=["remote-code", "transformers", "transformers-no-gate"],
)
@pytest.mark.parametrize(
    "ep,io_dtype,extra_options",
    [
        ("cpu", ir.DataType.FLOAT, {}),
        ("cuda", ir.DataType.FLOAT16, {}),
        ("cuda", ir.DataType.FLOAT16, {"use_paged_attention": True}),
    ],
    ids=["cpu-FLOAT", "cuda-FLOAT16", "cuda-FLOAT16-paged"],
)
def test_lfm3_graph_wiring(ep, io_dtype, extra_options, transformers_layout, use_attention_gate, use_sandwich_norm):
    model = _build_stand_in_lfm3(
        ep,
        io_dtype,
        extra_options,
        use_sandwich_norm,
        transformers_layout=transformers_layout,
        use_attention_gate=use_attention_gate,
    )
    graph = model.model.graph
    nodes = {node.name: node for node in graph}
    attention_op = "PagedAttention" if extra_options.get("use_paged_attention") else "GroupQueryAttention"

    for layer_id, layer_type in enumerate(LAYER_TYPES):
        if layer_type == "conv":
            continue
        prefix = f"/model/layers.{layer_id}/attn"
        (attention,) = [
            node for name, node in nodes.items() if name.startswith(f"{prefix}/") and node.op_type == attention_op
        ]
        # The window applies to the sliding layers only, and each layer rotates with its own type's RoPE caches.
        window = SLIDING_WINDOW if layer_type == "sliding_attention" else -1
        assert attention.attributes["local_window_size"].value == window
        attention_inputs = {value.name for value in attention.inputs if value is not None}
        assert {f"cos_cache_{layer_type}", f"sin_cache_{layer_type}"} <= attention_inputs
        assert not {f"cos_cache_{other}" for other in ROPE_PARAMETERS if other != layer_type} & attention_inputs

        if not use_attention_gate:
            assert not [name for name in nodes if name.startswith(f"{prefix}/gate/")]
            assert nodes[f"{prefix}/o_proj/MatMul"].inputs[0].producer() is attention
            continue
        # o_proj reads attention * sigmoid(gate_proj(x)): MatMul -> Sigmoid -> (Reshape) -> Mul -> (Reshape) -> o_proj,
        # with gate_proj reading the same normed input as the Q/K/V projections.
        gate = nodes[f"{prefix}/gate/Mul"]
        sigmoid = gate.inputs[1].producer().inputs[0].producer()
        assert sigmoid.op_type == "Sigmoid"
        assert sigmoid.inputs[0].producer() is nodes[f"{prefix}/gate/MatMul"]
        assert gate.inputs[0].producer().inputs[0].producer() is attention
        assert nodes[f"{prefix}/gate/MatMul"].inputs[0].name == f"/model/layers.{layer_id}/operator_layernorm/output_0"
        assert nodes[f"{prefix}/o_proj/MatMul"].inputs[0].producer().inputs[0].producer() is gate

    assert {name for name in graph.initializers if name.startswith(("cos_cache", "sin_cache"))} == {
        f"{cache}_{layer_type}" for cache in ("cos_cache", "sin_cache") for layer_type in ROPE_PARAMETERS
    }
    post_norms = [name for name in nodes if re.search(r"/post_(operator|ffn)_layernorm/", name)]
    assert len(post_norms) == (2 * len(LAYER_TYPES) if use_sandwich_norm else 0)
    # A sandwich norm reads its block's output and is what joins the residual stream at the next norm.
    for layer_id, layer_type in enumerate(LAYER_TYPES if use_sandwich_norm else []):
        layer = f"/model/layers.{layer_id}"
        block = f"{layer}/conv/out_proj" if layer_type == "conv" else f"{layer}/attn/o_proj"
        next_norm = "final_norm" if layer_id == len(LAYER_TYPES) - 1 else "operator"
        assert nodes[f"{layer}/post_operator_layernorm/LayerNorm"].inputs[0].name == f"{block}/MatMul/output_0"
        assert (
            nodes[f"{layer}/ffn_layernorm/SkipLayerNorm"].inputs[1].name == f"{layer}/post_operator_layernorm/output_0"
        )
        assert (
            nodes[f"/model/layers.{layer_id + 1}/{next_norm}_layernorm/SkipLayerNorm"].inputs[1].name
            == f"{layer}/post_ffn_layernorm/output_0"
        )


def _export_for_genai(tmp_path, name, hf_model, extra_options, ep="cpu", io_dtype=ir.DataType.FLOAT, config=None):
    """An export and its genai_config.json, written in the order of builder.py's create_model."""
    config = config or _stand_in_config()
    # The stand-in names a Hub checkpoint; a local folder keeps the generation config and tokenizer lookups offline.
    config._name_or_path = str(tmp_path)
    model = LFM3Model(config, io_dtype, io_dtype, ep, str(tmp_path / "cache"), extra_options)
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    output_dir = tmp_path / name
    output_dir.mkdir()
    model.save_model(str(output_dir))
    model.make_genai_config(config, {}, str(output_dir))
    return output_dir


def _seeded_lfm3():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return _stand_in_lfm3(_stand_in_config(), use_sandwich_norm=True)


def _generator(og, model_dir, batch_size, num_beams, max_length):
    model = og.Model(str(model_dir))
    params = og.GeneratorParams(model)
    # No EOS before max_length, so every run decodes through several evictions from the window cache.
    params.set_search_options(batch_size=batch_size, num_beams=num_beams, min_length=max_length, max_length=max_length)
    return og.Generator(model, params)


def _generate(og, model_dir, prompts, num_beams, max_length=128, as_tensor=False, search_logits=None):
    """Each prompt's best sequence, the logits of every step and the length of the sliding layer's KV buffer.
    Prompts of different lengths go in as one right-padded batch. Given search_logits, each step's search reads
    those instead of the model's."""
    generator = _generator(og, model_dir, len(prompts), num_beams, max_length)
    width = max(len(prompt) for prompt in prompts)
    pad = _stand_in_config().pad_token_id
    tokens = np.array([prompt + [pad] * (width - len(prompt)) for prompt in prompts], np.int32)
    generator.append_tokens(og.Tensor(tokens) if as_tensor else tokens)
    logits = []
    while not generator.is_done():
        logits.append(generator.get_logits())
        if search_logits is not None:
            generator.set_logits(search_logits[len(logits) - 1])
        generator.generate_next_token()
    sliding_past = generator.get_input(f"past_key_values.{LAYER_TYPES.index('sliding_attention')}.key")
    return [generator.get_sequence(row) for row in range(len(prompts))], np.stack(logits), sliding_past.shape[2]


def _prompts(*lengths):
    rng = np.random.default_rng(0)
    return [rng.integers(_stand_in_config().pad_token_id + 1, VOCAB_SIZE, size=length).tolist() for length in lengths]


runs_conv_state = pytest.mark.skipif(
    not ort_runs_causal_conv_with_state(),
    reason="the installed onnxruntime cannot run com.microsoft:CausalConvWithState",
)
# CUDA keeps no rows past the window, and the per-row prompt runs copy device memory.
on_cpu_and_cuda = pytest.mark.parametrize("ep,io_dtype", [("cpu", ir.DataType.FLOAT), ("cuda", ir.DataType.FLOAT16)])
# In fp16 a step of a padded batch and of its row alone differ by up to 2.4e-3 on an H100 and 7.3e-3 on an A10.
ATOL = {"cpu": 1e-4, "cuda": 1e-2}
CACHE_SLACK = {"cpu": 16, "cuda": 0}


def _import_genai(ep):
    og = pytest.importorskip("onnxruntime_genai")
    if ep == "cuda" and not og.is_cuda_available():
        pytest.skip("needs the CUDA build of onnxruntime_genai")
    return og


@runs_conv_state
@on_cpu_and_cuda
# Beam search turns off the shared past/present KV buffers and reorders the caches every step.
@pytest.mark.parametrize("num_beams", [1, 2])
# In the last two cases max_length is below the window, whose buffer ORT still wants whole; the last decodes a step.
@pytest.mark.parametrize(
    "prompt_length,max_length", [(10 * SLIDING_WINDOW, 128), (2, SLIDING_WINDOW - 1), (1, SLIDING_WINDOW - 1)]
)
def test_lfm3_windowed_kv_cache_matches_the_full_cache_in_onnxruntime_genai(
    tmp_path, ep, io_dtype, num_beams, prompt_length, max_length
):
    og = _import_genai(ep)
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {}, ep, io_dtype)
    full = _export_for_genai(tmp_path, "full", hf_model, {"windowed_kv_cache": False}, ep, io_dtype)
    prompts = _prompts(prompt_length)

    (sequence,), logits, sliding_length = _generate(og, windowed, prompts, num_beams, max_length)
    (expected_sequence,), expected_logits, _ = _generate(og, full, prompts, num_beams, max_length)

    assert sliding_length == max(SLIDING_WINDOW, min(SLIDING_WINDOW + CACHE_SLACK[ep], max_length))
    np.testing.assert_array_equal(sequence, expected_sequence)
    np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=ATOL[ep])


@runs_conv_state
def test_lfm3_windowed_kv_cache_appends_at_each_position(tmp_path):
    og = pytest.importorskip("onnxruntime_genai")
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {})
    full = _export_for_genai(tmp_path, "full", hf_model, {"windowed_kv_cache": False})

    def run(model_dir):
        generator = _generator(og, model_dir, 1, 1, 128)
        logits = []
        # Inside the window, one token, then past the window, each after tokens generated from the last append.
        for chunk in _prompts(3, 1, 2 * SLIDING_WINDOW + 1, 1):
            generator.append_tokens(np.array([chunk], np.int32))
            for _ in range(3):
                logits.append(generator.get_logits())
                generator.generate_next_token()
        # Conv state cannot be rewound, with any KV cache.
        with pytest.raises(RuntimeError, match="RewindTo is currently not supported for lfm3"):
            generator.rewind_to(1)
        return generator.get_sequence(0), np.stack(logits)

    sequence, logits = run(windowed)
    expected_sequence, expected_logits = run(full)

    np.testing.assert_array_equal(sequence, expected_sequence)
    np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=1e-4)


@runs_conv_state
@on_cpu_and_cuda
# The windowed attention op takes every token of a step as real, so the runtime runs each padded prompt alone.
@pytest.mark.parametrize("num_beams", [1, 2])
# Shorter than the window, longer than the window, and the padded row after the longest one.
@pytest.mark.parametrize("lengths", [(25, 40), (2, 40), (40, 25)])
# A pad token inside a prompt stays part of it: only trailing ones are padding.
@pytest.mark.parametrize("pad_inside", [False, True])
def test_lfm3_windowed_kv_cache_runs_a_padded_batch_like_each_prompt_alone(
    tmp_path, ep, io_dtype, lengths, num_beams, pad_inside
):
    og = _import_genai(ep)
    windowed = _export_for_genai(tmp_path, "windowed", _seeded_lfm3(), {}, ep, io_dtype)
    prompts = _prompts(*lengths)
    if pad_inside:
        prompts[0][0] = _stand_in_config().pad_token_id

    sequences, logits, _ = _generate(og, windowed, prompts, num_beams)

    width = max(lengths)
    for row, prompt in enumerate(prompts):
        # No padding, and as many new tokens as in the batch.
        max_length = len(prompt) + len(sequences[row]) - width
        # On an A10, fp16 rounds a batch of 1 and a batch of 2 differently, which flips near ties on this random model.
        reference = [prompt] if ep == "cpu" else [prompt, prompt]
        beams = slice(row * num_beams, (row + 1) * num_beams)
        # On an RTX 6000 Ada even a batch of 2 flips some, so on CUDA the prompt alone follows the batch's tokens.
        search_logits = None if ep == "cpu" else np.concatenate([logits[:, beams]] * len(reference), axis=1)
        expected_sequences, expected_logits, _ = _generate(
            og, windowed, reference, num_beams, max_length, search_logits=search_logits
        )
        np.testing.assert_array_equal(sequences[row][width:], expected_sequences[0][len(prompt) :])
        np.testing.assert_allclose(logits[:, beams], expected_logits[:, :num_beams], rtol=0, atol=ATOL[ep])


@runs_conv_state
def test_lfm3_windowed_kv_cache_takes_a_padded_batch_as_a_tensor(tmp_path):
    og = pytest.importorskip("onnxruntime_genai")
    windowed = _export_for_genai(tmp_path, "windowed", _seeded_lfm3(), {})
    prompts = _prompts(10, 40)

    sequences, logits, _ = _generate(og, windowed, prompts, 1, as_tensor=True)
    expected_sequences, expected_logits, _ = _generate(og, windowed, prompts, 1)

    np.testing.assert_array_equal(sequences, expected_sequences)
    np.testing.assert_array_equal(logits, expected_logits)


@runs_conv_state
def test_lfm3_padded_batch_takes_trailing_pad_tokens_as_padding_with_any_kv_cache(tmp_path):
    # A batch has no other record of a row's length, so a prompt that really ends in the pad token loses it, as it did
    # before window-sized KV caches.
    og = pytest.importorskip("onnxruntime_genai")
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {})
    full = _export_for_genai(tmp_path, "full", hf_model, {"windowed_kv_cache": False})
    short, long = _prompts(10, 40)
    ends_in_pad = [*short, _stand_in_config().pad_token_id]

    for model_dir in (windowed, full):
        sequences, logits, _ = _generate(og, model_dir, [ends_in_pad, long], 1)
        expected_sequences, expected_logits, _ = _generate(og, model_dir, [short, long], 1)
        np.testing.assert_array_equal(sequences[0], expected_sequences[0])
        np.testing.assert_array_equal(logits, expected_logits)


@runs_conv_state
def test_lfm3_batch_of_one_keeps_trailing_pad_tokens_with_any_kv_cache(tmp_path):
    # A batch of one gets an all-ones attention mask, so its prompt is not cut at the pad token.
    og = pytest.importorskip("onnxruntime_genai")
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {})
    full = _export_for_genai(tmp_path, "full", hf_model, {"windowed_kv_cache": False})
    (prompt,) = _prompts(10)
    ends_in_pad = [[*prompt, _stand_in_config().pad_token_id]]

    sequences, logits, _ = _generate(og, windowed, ends_in_pad, 1)
    expected_sequences, expected_logits, _ = _generate(og, full, ends_in_pad, 1)

    np.testing.assert_array_equal(sequences, expected_sequences)
    np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=ATOL["cpu"])


@runs_conv_state
@on_cpu_and_cuda
def test_lfm3_window_sized_caches_start_zeroed(tmp_path, ep, io_dtype):
    og = _import_genai(ep)
    windowed = _export_for_genai(tmp_path, "windowed", _seeded_lfm3(), {}, ep, io_dtype)
    name = f"past_key_values.{LAYER_TYPES.index('sliding_attention')}.key"

    # The second generator can get the memory the first one filled. Under beam search no shared buffer is zeroed, so
    # only the window's own zeroing clears it.
    for _ in range(2):
        generator = _generator(og, windowed, 1, 2, 128)
        assert not generator.get_input(name).any()
        generator.append_tokens(np.array(_prompts(40), np.int32))
        generator.generate_next_token()
        del generator


@runs_conv_state
def test_lfm3_padded_batch_with_window_sized_caches_takes_appends_only_once(tmp_path):
    og = pytest.importorskip("onnxruntime_genai")
    windowed = _export_for_genai(tmp_path, "windowed", _seeded_lfm3(), {})
    generator = _generator(og, windowed, 2, 1, 128)
    short, long = _prompts(2, 3)
    generator.append_tokens(np.array([[*short, _stand_in_config().pad_token_id], long], np.int32))

    with pytest.raises(RuntimeError, match="only be called once"):
        generator.append_tokens(np.array([long, long], np.int32))


@runs_conv_state
def test_lfm3_padded_batch_with_window_sized_caches_refuses_a_row_of_pad_tokens(tmp_path):
    og = pytest.importorskip("onnxruntime_genai")
    windowed = _export_for_genai(tmp_path, "windowed", _seeded_lfm3(), {})
    generator = _generator(og, windowed, 2, 1, 128)
    (prompt,) = _prompts(3)

    with pytest.raises(RuntimeError, match="row 1 of the batch has only pad tokens"):
        generator.append_tokens(np.array([prompt, [_stand_in_config().pad_token_id] * len(prompt)], np.int32))


@runs_conv_state
def test_lfm3_padded_batch_with_window_sized_caches_refuses_extra_outputs(tmp_path):
    og = pytest.importorskip("onnxruntime_genai")
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {"include_hidden_states": True})
    full = _export_for_genai(tmp_path, "full", hf_model, {"include_hidden_states": True, "windowed_kv_cache": False})

    # The rows go through in one run when none is padded, which fills the batch's hidden states.
    _generate(og, windowed, _prompts(40, 40), 1)
    with pytest.raises(RuntimeError, match="take no extra model inputs or outputs"):
        _generate(og, windowed, _prompts(10, 40), 1)
    # Full-length caches take the padded batch in one run, as before.
    _generate(og, full, _prompts(10, 40), 1)


@runs_conv_state
def test_lfm3_cuda_graph_capture_needs_full_length_kv_caches(tmp_path):
    og = _import_genai("cuda")
    hf_model = _seeded_lfm3()
    windowed = _export_for_genai(tmp_path, "windowed", hf_model, {}, "cuda", ir.DataType.FLOAT16)
    full = _export_for_genai(tmp_path, "full", hf_model, {"enable_cuda_graph": True}, "cuda", ir.DataType.FLOAT16)

    def generator_with_capture(model_dir):
        config = og.Config(str(model_dir))
        config.set_provider_option("cuda", "enable_cuda_graph", "1")
        model = og.Model(config)
        return og.Generator(model, og.GeneratorParams(model))

    with pytest.raises(RuntimeError, match="window-sized KV caches"):
        generator_with_capture(windowed)
    generator_with_capture(full)


@pytest.mark.parametrize(
    "ep,io_dtype,architecture,extra_options,windowed",
    [
        ("cpu", ir.DataType.FLOAT, "Lfm3ForCausalLM", {}, True),
        ("cuda", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {}, True),
        # The decoder of a multimodal checkpoint with its embeddings is a text model, which the runtime can run.
        ("cpu", ir.DataType.FLOAT, "Lfm3VlForConditionalGeneration", {}, True),
        ("cpu", ir.DataType.FLOAT, "Lfm3ForCausalLM", {"windowed_kv_cache": False}, False),
        ("cuda", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {"enable_cuda_graph": True}, False),
        ("cuda", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {"use_paged_attention": True}, False),
        ("webgpu", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {}, False),
        ("trt-rtx", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {}, False),
        # The decoder of the lfm3_vl pipeline
        ("cpu", ir.DataType.FLOAT, "Lfm3VlForConditionalGeneration", {"exclude_embeds": True}, True),
        ("cuda", ir.DataType.FLOAT16, "Lfm3VlForConditionalGeneration", {"exclude_embeds": True}, True),
        (
            "cuda",
            ir.DataType.FLOAT16,
            "Lfm3VlForConditionalGeneration",
            {"exclude_embeds": True, "enable_cuda_graph": True},
            False,
        ),
        ("webgpu", ir.DataType.FLOAT16, "Lfm3VlForConditionalGeneration", {"exclude_embeds": True}, False),
        # The decoder of the lfm3_audio pipeline
        ("cpu", ir.DataType.FLOAT, "Lfm3AudioForConditionalGeneration", {"exclude_embeds": True}, True),
        ("cuda", ir.DataType.FLOAT16, "Lfm3AudioForConditionalGeneration", {"exclude_embeds": True}, True),
        ("webgpu", ir.DataType.FLOAT16, "Lfm3AudioForConditionalGeneration", {"exclude_embeds": True}, False),
    ],
)
def test_lfm3_sliding_layers_keep_a_window_only_where_it_has_run(
    tmp_path, ep, io_dtype, architecture, extra_options, windowed
):
    config = _stand_in_config(architecture)
    multimodal = architecture in LFM3Model.MULTIMODAL
    hf_model = _nested_stand_in(config) if multimodal else _stand_in_lfm3(config, use_sandwich_norm=True)
    output_dir = _export_for_genai(tmp_path, "out", hf_model, extra_options, ep, io_dtype, config)

    model = onnx.load(output_dir / "model.onnx", load_external_data=False)
    sliding, full = (LAYER_TYPES.index(kind) for kind in ("sliding_attention", "full_attention"))

    def past_shape(layer):
        (past,) = [value for value in model.graph.input if value.name == f"past_key_values.{layer}.key"]
        return [dim.dim_param or dim.dim_value for dim in past.type.tensor_type.shape.dim]

    def attributes(layer):
        (attention,) = [
            node
            for node in model.graph.node
            if node.op_type in {"GroupQueryAttention", "PagedAttention"}
            and node.name.startswith(f"/model/layers.{layer}/attn/")
        ]
        return {attribute.name for attribute in attention.attribute}

    assert ("sliding_window_cache" in attributes(sliding)) == windowed
    assert "sliding_window_cache" not in attributes(full)
    assert (past_shape(sliding) != past_shape(full)) == windowed
    decoder = json.loads((output_dir / "genai_config.json").read_text(encoding="utf-8"))["model"]["decoder"]
    if windowed:
        assert decoder["sliding_window"]["window_size"] == SLIDING_WINDOW
        assert decoder["sliding_window"]["layers"] == [sliding]
        assert decoder["sliding_window"]["slide_inputs"] is False
    else:
        assert "sliding_window" not in decoder


def test_lfm3_export_cut_before_its_first_sliding_layer_has_no_window(tmp_path):
    # Even an empty sliding_window block makes the runtime refuse graph capture and run each padded prompt alone.
    limit = {"num_hidden_layers": LAYER_TYPES.index("sliding_attention")}
    output_dir = _export_for_genai(tmp_path, "out", _seeded_lfm3(), limit)

    decoder = json.loads((output_dir / "genai_config.json").read_text(encoding="utf-8"))["model"]["decoder"]
    assert "sliding_window" not in decoder


@pytest.mark.parametrize(
    "ep,io_dtype,architecture,extra_options",
    [
        ("trt-rtx", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {}),
        ("webgpu", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {}),
        ("cuda", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {"enable_cuda_graph": True}),
        ("cuda", ir.DataType.FLOAT16, "Lfm3ForCausalLM", {"use_paged_attention": True}),
    ],
)
def test_lfm3_warns_when_it_ignores_windowed_kv_cache(capsys, ep, io_dtype, architecture, extra_options):
    LFM3Model(
        _stand_in_config(architecture), io_dtype, io_dtype, ep, None, {**extra_options, "windowed_kv_cache": True}
    )

    assert capsys.readouterr().out.count("ignores windowed_kv_cache=true") == 1
    # Without the option nothing asked for the window, so nothing is ignored.
    LFM3Model(_stand_in_config(architecture), io_dtype, io_dtype, ep, None, extra_options)
    assert "ignores windowed_kv_cache" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "architecture,extra_options",
    [
        ("Lfm3ForCausalLM", {}),
        ("Lfm3VlForConditionalGeneration", {"exclude_embeds": True}),
        ("Lfm3AudioForConditionalGeneration", {"exclude_embeds": True}),
    ],
)
def test_lfm3_takes_windowed_kv_cache_where_it_has_run(capsys, architecture, extra_options):
    model = LFM3Model(
        _stand_in_config(architecture),
        ir.DataType.FLOAT,
        ir.DataType.FLOAT,
        "cpu",
        None,
        {**extra_options, "windowed_kv_cache": True},
    )

    assert model.uses_windowed_kv_cache()
    assert "ignores windowed_kv_cache=true" not in capsys.readouterr().out


@pytest.mark.parametrize("exclude_embeds", [False, True])
def test_lfm3_builds_the_decoder_of_a_multimodal_checkpoint(exclude_embeds):
    # LFM3-VL, LFM3-Audio and LFM3-Omni keep the decoder, and its final norm, under model.language_model.
    config = _stand_in_config("Lfm3VlForConditionalGeneration")
    hf_model = _nested_stand_in(config)
    model = LFM3Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {"exclude_embeds": exclude_embeds})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")

    graph = model.model.graph
    assert {"input_ids", "inputs_embeds"} & {value.name for value in graph.inputs} == {
        "inputs_embeds" if exclude_embeds else "input_ids"
    }
    nodes = {node.name for node in graph}
    assert f"/model/layers.{len(LAYER_TYPES) - 1}/post_ffn_layernorm/LayerNorm" in nodes
    assert f"/model/layers.{len(LAYER_TYPES)}/final_norm_layernorm/SkipLayerNorm" in nodes


@pytest.mark.parametrize(
    "rope_parameters",
    [
        ROPE_PARAMETERS,
        # transformers 5.15.0 adds flat rope_theta and rope_type entries next to the per-type ones.
        {**ROPE_PARAMETERS, "rope_theta": 1e6, "rope_type": "default"},
        # An entry without rope_type is the default RoPE.
        {
            layer_type: {k: v for k, v in params.items() if k != "rope_type"}
            for layer_type, params in ROPE_PARAMETERS.items()
        },
    ],
)
def test_lfm3_reads_rope_parameters_per_layer_type(rope_parameters):
    model = LFM3Model(
        _stand_in_config(rope_parameters=rope_parameters), ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {}
    )

    assert model.rope_cache_names == {
        layer_type: (f"cos_cache_{layer_type}", f"sin_cache_{layer_type}") for layer_type in ROPE_PARAMETERS
    }


def test_lfm3_builds_rope_caches_only_for_its_attention_layer_types():
    config = _stand_in_config(layer_types=["conv", "full_attention", "conv", "full_attention"])
    model = LFM3Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})

    assert model.rope_cache_names == {"full_attention": ("cos_cache_full_attention", "sin_cache_full_attention")}


@pytest.mark.parametrize("rope_type", ["default", "proportional"])
def test_lfm3_full_attention_rope_has_a_zero_frequency_tail(rope_type):
    full_attention = {**ROPE_PARAMETERS["full_attention"], "rope_type": rope_type}
    config = _stand_in_config(rope_parameters={**ROPE_PARAMETERS, "full_attention": full_attention})
    model = LFM3Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})

    cos, sin = model.make_lfm3_rope_caches("full_attention")

    # Both spellings, as transformers' proportional RoPE: partial_rotary_factor 0.5 of head_dim 16 rotates the
    # first 4 of 8 frequencies, spaced over the full head_dim, and leaves the other 4 at zero.
    inv_freq = torch.cat((1.0 / 1e6 ** (torch.arange(0, 8, 2).float() / 16), torch.zeros(4)))
    angles = torch.outer(torch.arange(model.context_length).float(), inv_freq)
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())


@pytest.mark.parametrize(
    "config_kwargs,error,message",
    [
        (
            {"rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}},
            NotImplementedError,
            "per attention layer type",
        ),
        (
            {
                "rope_parameters": {
                    **ROPE_PARAMETERS,
                    "sliding_attention": {"rope_type": "yarn", "rope_theta": 1e4, "factor": 4.0},
                }
            },
            NotImplementedError,
            "sliding_attention RoPE",
        ),
        # transformers 5.15.0 loads the checkpoints' conv layers as linear_attention.
        (
            {"layer_types": ["linear_attention", "full_attention", "conv", "sliding_attention"]},
            ValueError,
            "linear_attention",
        ),
    ],
)
def test_lfm3_refuses_configs_it_cannot_export(config_kwargs, error, message):
    with pytest.raises(error, match=message):
        LFM3Model(_stand_in_config(**config_kwargs), ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})


@pytest.mark.parametrize(
    "ep,io_dtype,error",
    [
        ("cpu", ir.DataType.FLOAT, None),
        ("cuda", ir.DataType.FLOAT16, None),
        ("webgpu", ir.DataType.FLOAT16, None),
        ("cuda", ir.DataType.FLOAT, "selects MultiHeadAttention"),
        ("dml", ir.DataType.FLOAT, "selects MultiHeadAttention"),
        ("cpu", ir.DataType.FLOAT16, "selects MultiHeadAttention"),
        # DML's GroupQueryAttention ignores local_window_size.
        ("dml", ir.DataType.FLOAT16, "DML"),
    ],
)
def test_lfm3_needs_an_attention_op_with_a_sliding_window(ep, io_dtype, error):
    def build():
        return LFM3Model(_stand_in_config(), io_dtype, io_dtype, ep, None, {})

    if error is None:
        assert build().attention_attrs["op_type"] == "GroupQueryAttention"
    else:
        with pytest.raises(NotImplementedError, match=error):
            build()


@pytest.mark.parametrize(
    "architecture,ep,io_dtype,causal",
    [
        ("D1Model", "cpu", ir.DataType.FLOAT, {"full_attention": 0, "sliding_attention": None}),
        ("D1Model", "cuda", ir.DataType.FLOAT16, {"full_attention": 0, "sliding_attention": None}),
        (
            "Lfm3VlForConditionalGeneration",
            "cpu",
            ir.DataType.FLOAT,
            {"full_attention": None, "sliding_attention": None},
        ),
    ],
)
def test_lfm3_causal_attribute_per_layer_type(architecture, ep, io_dtype, causal):
    graph = build_stand_in_d1(_stand_in_config(architecture), ep, io_dtype).model.graph

    for layer_id, layer_type in enumerate(LAYER_TYPES):
        if layer_type == "conv":
            continue
        (attention,) = [
            node
            for node in graph
            if node.name.startswith(f"/model/layers.{layer_id}/attn/") and node.op_type == "GroupQueryAttention"
        ]
        attribute = attention.attributes.get("causal")
        assert (None if attribute is None else attribute.value) == causal[layer_type]


def _prefill_logits(session, model, tokens):
    feeds = {"input_ids": np.array([tokens], np.int64), "attention_mask": np.ones((1, len(tokens)), np.int64)}
    return session.run(["logits"], {**feeds, **_empty_past(session, model)})[0][0]


@pytest.mark.skipif(
    not ort_runs_causal_conv_with_state(),
    reason="the installed onnxruntime cannot run com.microsoft:CausalConvWithState",
)
@pytest.mark.skipif(
    not ort_runs_bidirectional_group_query_attention(),
    reason="the installed onnxruntime has no causal attribute on GroupQueryAttention",
)
def test_d1_export_reads_later_tokens_where_a_causal_export_cannot(tmp_path):
    tokens = np.random.default_rng(0).integers(1, VOCAB_SIZE, size=3 * SLIDING_WINDOW).tolist()
    changed = [*tokens[:-1], (tokens[-1] + 1) % VOCAB_SIZE]
    d1_model = build_stand_in_d1(_stand_in_config("D1Model"))
    causal_model = build_stand_in_d1(_stand_in_config("Lfm3VlForConditionalGeneration"))
    d1_session, causal_session = _session(tmp_path, d1_model, "d1"), _session(tmp_path, causal_model, "causal")

    logits = _prefill_logits(d1_session, d1_model, tokens)
    causal_logits = _prefill_logits(causal_session, causal_model, tokens)

    # The first token reads the last one only through the full-attention layer's causal=0.
    assert np.abs(_prefill_logits(causal_session, causal_model, changed)[0] - causal_logits[0]).max() < 1e-5
    assert np.abs(_prefill_logits(d1_session, d1_model, changed)[0] - logits[0]).max() > 1e-2

    # The answer is read at the last position, which the earlier tokens reach through the sliding layer.
    assert np.abs(logits[-1] - causal_logits[-1]).max() > 0.1


@pytest.mark.parametrize(
    "ep,io_dtype,extra_options,error",
    [
        ("webgpu", ir.DataType.FLOAT16, {}, "causal=0, which ONNX Runtime has on CPU and CUDA, not webgpu"),
        ("webgpu", ir.DataType.FLOAT, {}, "causal=0, which ONNX Runtime has on CPU and CUDA, not webgpu"),
        ("js", ir.DataType.FLOAT, {}, "causal=0, which ONNX Runtime has on CPU and CUDA, not js"),
        ("dml", ir.DataType.FLOAT16, {}, "causal=0, which ONNX Runtime has on CPU and CUDA, not dml"),
        ("trt-rtx", ir.DataType.FLOAT16, {}, "causal=0, which ONNX Runtime has on CPU and CUDA, not trt-rtx"),
        ("cuda", ir.DataType.FLOAT16, {"use_paged_attention": True}, "PagedAttention"),
        ("cpu", ir.DataType.FLOAT, {"exclude_embeds": True}, "exclude_embeds=true is not supported"),
        # The same refusals as LFM3 text.
        ("cuda", ir.DataType.FLOAT, {}, "selects MultiHeadAttention"),
        ("cpu", ir.DataType.FLOAT16, {}, "selects MultiHeadAttention"),
    ],
)
def test_d1_refuses_what_cannot_run_causal_0(ep, io_dtype, extra_options, error):
    with pytest.raises(NotImplementedError, match=error):
        LFM3Model(_stand_in_config("D1Model"), io_dtype, io_dtype, ep, None, extra_options)


@pytest.mark.parametrize(
    "overrides,error",
    [
        # d1-Omni-2B is also a D1Model.
        ({"model_type": "lfm3_omni"}, "not lfm3_omni"),
        ({"d1_attention": "causal"}, "d1_attention=causal"),
    ],
)
def test_d1_refuses_other_d1_checkpoints(overrides, error):
    with pytest.raises(NotImplementedError, match=error):
        LFM3Model(_stand_in_config("D1Model", **overrides), ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})


@pytest.mark.parametrize("ep,io_dtype", [("cpu", ir.DataType.FLOAT), ("cuda", ir.DataType.FLOAT16)])
def test_lfm3_omni_refuses_exclude_embeds(ep, io_dtype):
    # The runtime has no lfm3_omni pipeline to feed this decoder's inputs_embeds.
    with pytest.raises(NotImplementedError, match="no lfm3_omni pipeline"):
        LFM3Model(
            _stand_in_config("Lfm3OmniForConditionalGeneration"), io_dtype, io_dtype, ep, None, {"exclude_embeds": True}
        )


def test_lfm3_paged_conv_layers_keep_each_sequence_apart():
    model = _build_stand_in_lfm3("cuda", ir.DataType.FLOAT16, {"use_paged_attention": True})

    graph = model.model.graph
    conv_layers = [layer_id for layer_id, layer_type in enumerate(LAYER_TYPES) if layer_type == "conv"]
    conv_nodes = [
        ("in_proj/MatMul", "MatMul"),
        ("Split", "Split"),
        ("Mul_1", "Mul"),
        ("VarlenCausalConvWithState", "VarlenCausalConvWithState"),
        ("Mul_2", "Mul"),
        ("out_proj/MatMul", "MatMul"),
    ]
    assert [(node.name, node.op_type) for node in graph if "/conv/" in node.name] == [
        (f"/model/layers.{layer_id}/conv/{name}", op_type) for layer_id in conv_layers for name, op_type in conv_nodes
    ]
    for layer_id in conv_layers:
        conv = graph.node(f"/model/layers.{layer_id}/conv/VarlenCausalConvWithState")
        assert conv.attributes["activation"].value == "none"
    check_node_shapes(ir.serde.serialize_model(model.model))


def test_lfm3_paged_conv_layers_need_cuda():
    with pytest.raises(NotImplementedError, match="CUDA only"):
        LFM3Model(
            _stand_in_config(), ir.DataType.FLOAT16, ir.DataType.FLOAT16, "webgpu", None, {"use_paged_attention": True}
        )


def _load_builder_entrypoint_module():
    spec = importlib.util.spec_from_file_location("models_builder_entrypoint", BUILDERS_DIR.parent / "builder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "architecture,loader,text_type,pipeline_type",
    [
        # builder.py leaves the architecture as the model type of a text checkpoint, which the genai config
        # shortens to "lfm3".
        ("Lfm3ForCausalLM", "AutoModelForCausalLM", "Lfm3ForCausalLM", "Lfm3ForCausalLM"),
        # LFM3-Omni refuses exclude_embeds until the runtime has an lfm3_omni pipeline, and d1-2B until the builder
        # writes its vision and embedding models.
        ("Lfm3OmniForConditionalGeneration", "AutoModelForMultimodalLM", "lfm3", None),
        ("D1Model", "AutoModel", "lfm3", None),
    ],
)
def test_lfm3_architectures_pick_the_loader_and_the_model_type(
    monkeypatch, tmp_path, architecture, loader, text_type, pipeline_type
):
    builder_module = _load_builder_entrypoint_module()
    captured = {}

    class RecordingLFM3Model(builder_module.LFM3Model):
        def make_genai_config(self, *args):
            self.resolve_transformers_class = lambda class_name: class_name
            captured[self.exclude_embeds] = (self.resolve_model_loader(), self.model_type)

        def save_processing(self, *args):
            pass

    monkeypatch.setattr(builder_module, "LFM3Model", RecordingLFM3Model)
    config = _stand_in_config(architecture)
    model_types = {False: text_type}
    if pipeline_type:
        model_types[True] = pipeline_type
    for exclude_embeds in model_types:
        builder_module.create_model(
            config._name_or_path,
            str(tmp_path / "input"),
            str(tmp_path / "output"),
            "fp32",
            "cpu",
            str(tmp_path / "cache"),
            config_only=True,
            exclude_embeds=exclude_embeds,
            hf_details={"extra_kwargs": {}, "hf_name": config._name_or_path, "hf_config": config},
        )

    assert captured == {mode: (loader, model_type) for mode, model_type in model_types.items()}


@pytest.mark.parametrize(
    "switch_token_ids,existing,expected",
    [
        # LFM3-Audio / LFM3-Omni: <|audio_start|>, <|mixed_start|>, <|text_end|>
        ([125012, 125015, 125014], [124900, 125014], [124900, 125014, 125012, 125015]),
        ([125012, 125015, 125014], 124900, [124900, 125012, 125015, 125014]),
        # LFM3-1.7B / LFM3-VL
        ([], [124900], [124900]),
    ],
)
def test_lfm3_stops_where_the_model_starts_speaking(switch_token_ids, existing, expected):
    # After <|audio_start|> or <|mixed_start|> LFM3-Audio and LFM3-Omni answer in speech, which this
    # runtime cannot generate for LFM3, so generation has to end there.
    builder = LFM3Model.__new__(LFM3Model)
    builder.layer_types = ["conv", "sliding_attention"]
    builder.conv_L_cache = 3
    builder.modality_switch_token_ids = switch_token_ids
    genai_config = {"model": {"decoder": {}, "eos_token_id": existing}}

    builder.update_genai_config(genai_config)

    assert genai_config["model"]["eos_token_id"] == expected
    assert genai_config["model"]["decoder"]["layer_types"] == ["conv", "sliding_attention"]
