# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from __future__ import annotations

import types

import numpy as np
import pytest
from _builder_test_utils import load_builder_module

torch = pytest.importorskip("torch")

base_module = load_builder_module("base")
nanbeige_module = load_builder_module("nanbeige")
ir = base_module.ir
Model = base_module.Model
NanbeigeModel = nanbeige_module.NanbeigeModel


class _RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class _TinyAttention(torch.nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, rope_theta: float):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.q_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = torch.nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def _apply_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(positions.float(), inv_freq)
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
        x1, x2 = x[..., : self.head_dim // 2], x[..., self.head_dim // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self._apply_rope(q, positions)
        k = self._apply_rope(k, positions)
        repeat = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        attn = torch.softmax(scores + mask, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _TinyMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = _TinyAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.rope_theta,
        )
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _TinyMLP(config.hidden_size, config.intermediate_size)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions)
        return x + self.mlp(self.post_attention_layernorm(x))


class _TinyNanbeigeModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_loops = config.num_loops
        self.skip_loop_final_norm = config.skip_loop_final_norm
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = torch.nn.ModuleList([_TinyDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.model.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_tokens(input_ids)
        positions = torch.arange(input_ids.shape[1])
        for loop_idx in range(self.num_loops):
            for layer in self.model.layers:
                x = layer(x, positions)
            if loop_idx == self.num_loops - 1 or not self.skip_loop_final_norm:
                x = self.model.norm(x)
        return self.lm_head(x)


def _make_tiny_config(**overrides):
    defaults = {
        "_name_or_path": "tiny-nanbeige",
        "architectures": ["NanbeigeForCausalLM"],
        "model_type": "nanbeige",
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_loops": 2,
        "skip_loop_final_norm": False,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def test_nanbeige_init_expands_layers_and_layer_types_and_restores_config(monkeypatch):
    seen = {}

    def fake_super_init(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        seen["num_hidden_layers"] = config.num_hidden_layers
        seen["layer_types"] = list(config.layer_types)
        self.num_layers = config.num_hidden_layers
        self.model_type = "llama"

    monkeypatch.setattr(Model, "__init__", fake_super_init)

    orig_layer_types = ["full_attention", "sliding_attention"]
    config = types.SimpleNamespace(
        num_hidden_layers=2,
        num_loops=2,
        skip_loop_final_norm=False,
        layer_types=orig_layer_types,
    )
    model = NanbeigeModel(config, "fp16", "int4", "webgpu", "/tmp", {})

    assert seen["num_hidden_layers"] == 4
    assert seen["layer_types"] == ["full_attention", "sliding_attention", "full_attention", "sliding_attention"]
    assert config.num_hidden_layers == 2
    assert config.layer_types is orig_layer_types
    assert model.num_physical_layers == 2
    assert model.num_loops == 2
    assert model.skip_loop_final_norm is False
    assert model.model_type == "nanbeige"


def test_nanbeige_init_reads_nested_text_config_and_restores_fields(monkeypatch):
    seen = {}

    def fake_super_init(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        seen["num_hidden_layers"] = config.num_hidden_layers
        seen["layer_types"] = list(config.layer_types)
        self.num_layers = config.num_hidden_layers
        self.model_type = "llama"

    monkeypatch.setattr(Model, "__init__", fake_super_init)

    orig_layer_types = ["full_attention", "sliding_attention"]
    text_cfg = types.SimpleNamespace(
        num_hidden_layers=2,
        num_loops=2,
        skip_loop_final_norm=True,
        layer_types=orig_layer_types,
    )
    config = types.SimpleNamespace(text_config=text_cfg)
    model = NanbeigeModel(config, "fp16", "int4", "webgpu", "/tmp", {})

    assert seen["num_hidden_layers"] == 4
    assert seen["layer_types"] == ["full_attention", "sliding_attention", "full_attention", "sliding_attention"]
    assert config.num_hidden_layers == 2
    assert config.layer_types is orig_layer_types
    assert text_cfg.num_hidden_layers == 2
    assert text_cfg.layer_types is orig_layer_types
    assert model.num_physical_layers == 2
    assert model.num_loops == 2
    assert model.skip_loop_final_norm is True


@pytest.mark.parametrize("use_mapping", [False, True])
def test_nanbeige_init_prefers_text_config_over_outer_config(monkeypatch, use_mapping):
    seen = {}

    def fake_super_init(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        seen["num_hidden_layers"] = config.num_hidden_layers
        seen["layer_types"] = list(config.layer_types)
        self.num_layers = config.num_hidden_layers
        self.model_type = "llama"

    monkeypatch.setattr(Model, "__init__", fake_super_init)

    text_layer_types = ["full_attention", "sliding_attention"]
    outer_layer_types = ["full_attention"] * 9
    text_cfg_dict = {
        "num_hidden_layers": 2,
        "num_loops": 3,
        "skip_loop_final_norm": True,
        "layer_types": text_layer_types,
    }
    text_cfg = text_cfg_dict if use_mapping else types.SimpleNamespace(**text_cfg_dict)
    config = types.SimpleNamespace(
        num_hidden_layers=9,
        num_loops=1,
        skip_loop_final_norm=False,
        layer_types=outer_layer_types,
        text_config=text_cfg,
    )
    model = NanbeigeModel(config, "fp16", "int4", "webgpu", "/tmp", {})

    assert seen["num_hidden_layers"] == 6
    assert seen["layer_types"] == text_layer_types * 3
    assert config.num_hidden_layers == 9
    assert config.layer_types is outer_layer_types
    assert model.num_physical_layers == 2
    assert model.num_loops == 3
    assert model.skip_loop_final_norm is True


def test_nanbeige_rejects_num_hidden_layers_extra_option_for_looped_models():
    config = types.SimpleNamespace(num_hidden_layers=22, num_loops=2, skip_loop_final_norm=False)
    with pytest.raises(ValueError, match="num_hidden_layers"):
        NanbeigeModel(config, "fp16", "int4", "webgpu", "/tmp", {"num_hidden_layers": "4"})


def test_nanbeige_single_loop_delegates_to_base_make_model(monkeypatch):
    delegated = []

    def fake_base_make_model(self, input_path):
        delegated.append(input_path)

    monkeypatch.setattr(Model, "make_model", fake_base_make_model)

    model = NanbeigeModel.__new__(NanbeigeModel)
    model.num_loops = 1
    model.make_model("/fake/path")

    assert delegated == ["/fake/path"]


@pytest.mark.parametrize("skip_loop_final_norm", [False, True])
def test_nanbeige_make_model_unrolls_loops_shares_weights_and_records_boundary_tap(monkeypatch, skip_loop_final_norm):
    embed = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(32, 8)))
    phys_layers = [types.SimpleNamespace(tag="layer0"), types.SimpleNamespace(tag="layer1")]
    final_norm = types.SimpleNamespace(weight="norm_w")
    lm_head = types.SimpleNamespace(weight="head_w")

    class FakeWeights:
        def __init__(self):
            self.embedding = embed

        def modules(self):
            return [embed, *phys_layers, final_norm, lm_head]

    model = NanbeigeModel.__new__(NanbeigeModel)
    model.num_physical_layers = 2
    model.num_loops = 2
    model.skip_loop_final_norm = skip_loop_final_norm
    model.loop_state = None
    model.vocab_size = 32
    model.exclude_embeds = False
    model.exclude_lm_head = False
    model.aux_hidden_state_layers = (2,)
    model.aux_hidden_state_taps = {}
    model.layernorm_attrs = {"simple": True, "root_input": None, "skip_input": None, "first_layernorm": True}
    model.values = {}
    initializers = {}
    model.model = types.SimpleNamespace(graph=types.SimpleNamespace(initializers=initializers))

    calls = {"layers": [], "layernorms": [], "lm_head": 0}

    def fake_base_make_initializer(self, tensor, /, name, *, to=None, raw=False):
        val = types.SimpleNamespace(name=name, tensor=tensor, dtype="FLOAT")
        self.values[name] = val
        initializers[name] = val

    monkeypatch.setattr(Model, "make_initializer", fake_base_make_initializer)

    def make_layer(layer_id, layer):
        calls["layers"].append((layer_id, layer.tag, model.layernorm_attrs["first_layernorm"]))
        # Simulate an unfused weight replaced by a fused weight (like make_mlp_proj_fused).
        pre_fused = f"model.layers.{layer_id}.mlp.gate_proj.MatMul.weight"
        fused = f"model.layers.{layer_id}.mlp.gate_up_proj.MatMul.weight"
        model.make_initializer("raw", pre_fused)
        model.values.pop(pre_fused, None)
        initializers.pop(pre_fused, None)
        model.make_initializer("fused", fused)
        model.layernorm_attrs["first_layernorm"] = False

    def make_layernorm(layer_id, layernorm, skip, simple, location):
        calls["layernorms"].append((layer_id, location, model.layernorm_attrs["last_layernorm"]))
        model.make_initializer(layernorm.weight, f"model.layers.{layer_id}.{location}_layernorm.weight")
        output_name = f"/norm/{layer_id}/{location}"
        model.values[output_name] = types.SimpleNamespace(name=output_name, dtype="FLOAT")
        model.layernorm_attrs["output_0"] = output_name

    def noop(*_args, **_kwargs):
        return None

    def load_weights(_path):
        return FakeWeights()

    def is_layer(module):
        return module in phys_layers

    def has_final_norm(module, _weights):
        return module is final_norm

    def has_lm_head(module):
        return module is lm_head

    def make_lm_head(_module):
        calls["lm_head"] += 1

    model.make_inputs_and_outputs = noop
    model.load_weights = load_weights
    model.make_preprocessing_nodes = noop
    model.make_embedding = noop
    model.is_layer = is_layer
    model.has_final_norm = has_final_norm
    model.has_lm_head = has_lm_head
    model.make_layer = make_layer
    model.make_layernorm = make_layernorm
    model.make_lm_head = make_lm_head
    model.make_aux_hidden_states = noop
    model.make_postprocessing_nodes = noop

    model.make_model("/fake/path")

    assert model.loop_state is None
    assert [c[:2] for c in calls["layers"]] == [(0, "layer0"), (1, "layer1"), (2, "layer0"), (3, "layer1")]
    assert calls["lm_head"] == 1

    # Loop 1 fused weights reuse loop 0 initializers without registering duplicates.
    assert model.values["model.layers.2.mlp.gate_up_proj.MatMul.weight"] is model.values[
        "model.layers.0.mlp.gate_up_proj.MatMul.weight"
    ]
    assert model.values["model.layers.3.mlp.gate_up_proj.MatMul.weight"] is model.values[
        "model.layers.1.mlp.gate_up_proj.MatMul.weight"
    ]
    assert "model.layers.2.mlp.gate_up_proj.MatMul.weight" not in initializers
    assert "model.layers.3.mlp.gate_up_proj.MatMul.weight" not in initializers

    if skip_loop_final_norm:
        assert calls["layernorms"] == [(4, "final_norm", True)]
        assert calls["layers"][2][2] is False
    else:
        assert calls["layernorms"] == [(2, "loop_0_final_norm", False), (4, "final_norm", True)]
        assert calls["layers"][2][2] is True
        assert model.aux_hidden_state_taps[2] == ("/norm/2/loop_0_final_norm", "FLOAT")
        assert model.values["model.layers.4.final_norm_layernorm.weight"] is model.values[
            "model.layers.2.loop_0_final_norm_layernorm.weight"
        ]
        assert "model.layers.4.final_norm_layernorm.weight" not in initializers


@pytest.mark.parametrize("skip_loop_final_norm", [False, True])
def test_nanbeige_real_graph_matches_pytorch_prefill_and_decode(tmp_path, skip_loop_final_norm):
    ort = pytest.importorskip("onnxruntime")
    if not hasattr(ort, "InferenceSession"):
        pytest.skip("onnxruntime is not installed")
    if not hasattr(ir, "save"):
        pytest.skip("onnx_ir is not installed")

    config = _make_tiny_config(
        skip_loop_final_norm=skip_loop_final_norm,
        layer_types=["full_attention", "full_attention"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        pt_model = _TinyNanbeigeModel(config).eval()
        # Use non-unit norm weights so a missing/wrong inter-loop norm visibly changes logits.
        with torch.no_grad():
            pt_model.model.norm.weight.uniform_(0.5, 1.5)

    extra_options = {} if skip_loop_final_norm else {"aux_hidden_state_layers": "2"}
    builder = NanbeigeModel(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, extra_options)

    def load_weights(_path):
        return pt_model

    builder.load_weights = load_weights
    builder.make_model("")

    # Verify surviving fused weights are shared across loops (4 logical layers, 2 physical sets).
    layer_matmuls = [
        node.inputs[1].name
        for node in builder.model.graph
        if node.op_type == "MatMul" and "lm_head" not in node.name
    ]
    assert len(layer_matmuls) > 0
    assert len(set(layer_matmuls)) * 2 == len(layer_matmuls)

    onnx_path = tmp_path / "model.onnx"
    ir.save(builder.model, onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    in_names = [inp.name for inp in session.get_inputs()]
    out_names = [out.name for out in session.get_outputs()]
    pkv_inputs = [n for n in in_names if n.startswith("past_key_values.")]
    assert len(pkv_inputs) == 8  # 2 physical layers x 2 loops x (key, value)
    if not skip_loop_final_norm:
        assert "aux_hidden_states" in out_names

    tokens = [3, 11, 7, 19, 5]
    with torch.no_grad():
        pt_logits = pt_model(torch.tensor([tokens], dtype=torch.long)).numpy()

    def run_step(ids, past=None):
        past_len = 0 if past is None else past["present.0.key"].shape[2]
        feeds = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, past_len + len(ids)), dtype=np.int64),
        }
        if "position_ids" in in_names:
            feeds["position_ids"] = np.arange(past_len, past_len + len(ids), dtype=np.int64)[None, :]
        for i in range(4):
            if past is None:
                feeds[f"past_key_values.{i}.key"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
                feeds[f"past_key_values.{i}.value"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
            else:
                feeds[f"past_key_values.{i}.key"] = past[f"present.{i}.key"]
                feeds[f"past_key_values.{i}.value"] = past[f"present.{i}.value"]
        return dict(zip(out_names, session.run(None, feeds), strict=True))

    prefill = run_step(tokens[:-1])
    np.testing.assert_allclose(prefill["logits"][0], pt_logits[0, :-1], atol=1e-4, rtol=1e-4)

    decode = run_step([tokens[-1]], past=prefill)
    np.testing.assert_allclose(decode["logits"][0, -1], pt_logits[0, -1], atol=1e-4, rtol=1e-4)


def test_nanbeige_mixed_width_quantization_avoids_scale_collision(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    if not hasattr(ort, "InferenceSession"):
        pytest.skip("onnxruntime is not installed")
    if not hasattr(ir, "save"):
        pytest.skip("onnx_ir is not installed")

    # 8 physical layers x 2 loops = 16 logical layers so mixed_layers promotes logical
    # layer 0 (INT8) while leaving its loop-1 counterpart layer 8 at INT4.
    config = _make_tiny_config(num_hidden_layers=8, num_loops=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        pt_model = _TinyNanbeigeModel(config).eval()

    builder = NanbeigeModel(
        config,
        ir.DataType.FLOAT,
        ir.DataType.INT4,
        "cpu",
        None,
        {"matmul_mixed_precision": "mixed_layers:int8"},
    )

    def load_weights(_path):
        return pt_model

    builder.load_weights = load_weights
    builder.make_model("")
    builder.model = builder.to_nbits()

    # Check both INT4 and INT8 MatMulNBits nodes exist, all scale names are unique per bit width,
    # and same-width pairs (e.g. o_proj, which stays INT4 on both loops) still share weights.
    nbits_nodes = [node for node in builder.model.graph if node.op_type == "MatMulNBits" and "lm_head" not in node.name]
    bits_seen = {node.attributes["bits"].as_int() for node in nbits_nodes}
    assert bits_seen == {4, 8}

    o_proj_weights = [node.inputs[1].name for node in nbits_nodes if "/attn/o_proj/" in node.name]
    assert len(o_proj_weights) == 16
    assert len(set(o_proj_weights)) == 8

    onnx_path = tmp_path / "model_mixed.onnx"
    ir.save(builder.model, onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    feeds = {
        "input_ids": np.array([[3, 11, 7]], dtype=np.int64),
        "attention_mask": np.ones((1, 3), dtype=np.int64),
    }
    for i in range(16):
        feeds[f"past_key_values.{i}.key"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
        feeds[f"past_key_values.{i}.value"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
    outputs = session.run(None, feeds)
    assert outputs[0].shape == (1, 3, config.vocab_size)


def test_nanbeige_mixed_width_fused_gate_up_proj_avoids_scale_collision(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    if not hasattr(ort, "InferenceSession"):
        pytest.skip("onnxruntime is not installed")
    if not hasattr(ir, "save"):
        pytest.skip("onnx_ir is not installed")

    config = _make_tiny_config(num_hidden_layers=2, num_loops=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        pt_model = _TinyNanbeigeModel(config).eval()

    builder = NanbeigeModel(config, ir.DataType.FLOAT, ir.DataType.INT4, "cpu", None, {})
    # Upgrade loop-0 layer 0's gate/up projections to INT8 so make_mlp_proj_fused emits an
    # INT8 fused gate_up_proj on layer 0 while its loop-1 counterpart (layer 2) stays INT4.
    builder.int4_customized_weight_config["/model/layers.0/mlp/gate_proj/MatMul"] = {"bits": 8}
    builder.int4_customized_weight_config["/model/layers.0/mlp/up_proj/MatMul"] = {"bits": 8}

    def load_weights(_path):
        return pt_model

    builder.load_weights = load_weights
    builder.make_model("")
    builder.model = builder.to_nbits()

    gate_up_nodes = {
        node.name: node
        for node in builder.model.graph
        if node.op_type == "MatMulNBits" and "/mlp/gate_up_proj/" in node.name
    }
    assert len(gate_up_nodes) == 4
    by_layer = {int(name.split("layers.")[1].split("/")[0]): node for name, node in gate_up_nodes.items()}

    assert by_layer[0].attributes["bits"].as_int() == 8
    assert by_layer[2].attributes["bits"].as_int() == 4
    assert by_layer[0].inputs[1].name != by_layer[2].inputs[1].name
    assert by_layer[0].inputs[2].name != by_layer[2].inputs[2].name

    # Same-width fused pairs (layer 1 and layer 3, both INT4) still share quantized weights.
    assert by_layer[1].attributes["bits"].as_int() == 4
    assert by_layer[3].attributes["bits"].as_int() == 4
    assert by_layer[1].inputs[1].name == by_layer[3].inputs[1].name

    onnx_path = tmp_path / "model_fused_mixed.onnx"
    ir.save(builder.model, onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    feeds = {
        "input_ids": np.array([[3, 11, 7]], dtype=np.int64),
        "attention_mask": np.ones((1, 3), dtype=np.int64),
    }
    for i in range(4):
        feeds[f"past_key_values.{i}.key"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
        feeds[f"past_key_values.{i}.value"] = np.zeros((1, 2, 0, 16), dtype=np.float32)
    outputs = session.run(None, feeds)
    assert outputs[0].shape == (1, 3, config.vocab_size)
