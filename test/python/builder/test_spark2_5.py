# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Spark2_5 (X2.5/X2.6) builder tests. Run with:
python -m pytest test/python/builder/test_spark2_5.py -v --noconftest
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
# safetensors.torch hard-imports torch; skip the module when either is missing.
save_file = pytest.importorskip("safetensors.torch").save_file

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "python" / "py"))

ir = pytest.importorskip("onnx_ir")

from models.builders.spark2_5 import Spark2_5Model  # noqa: E402


def make_config(**overrides):
    cfg = types.SimpleNamespace(
        architectures=["Spark2_5ForCausalLM"],
        model_type="spark2_5",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        # Must differ from hidden_size/intermediate_size: base.has_lm_head (base.py:7215)
        # treats any Linear with out_features == vocab_size as an LM head.
        vocab_size=96,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        sliding_window=8,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000.0},
            "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000.0},
        },
        rms_norm_eps=1e-6,
        hidden_act="gelu",
        attention_bias=False,
        mlp_bias=False,
        headwise_attn_output_gate=True,
        gate_attn_act_mode="sigmoid",
        tie_word_embeddings=True,
        max_position_embeddings=128,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def make_model(**overrides):
    return Spark2_5Model(
        make_config(**overrides),
        io_dtype=ir.DataType.FLOAT,
        onnx_dtype=ir.DataType.FLOAT,
        ep="cpu",
        cache_dir=None,
        extra_options={},
    )


class TestSpark2_5Config:  # noqa: N801
    def test_layer_types_and_window(self):
        m = make_model()
        assert m.window_size == 8
        assert [m.is_local(i) for i in range(4)] == [True, True, True, False]

    def test_rope_thetas_and_dims(self):
        m = make_model()
        assert m.rope_attrs["theta"] == 5000000.0
        assert m.rope_local_theta == 10000.0
        assert m.global_rotary_dim == 4  # head_dim 16 * 0.25
        assert m.rope_local_partial == 1.0

    def test_attention_scale(self):
        m = make_model()
        assert m.attention_attrs["scale"] == pytest.approx(16**-0.5)

    def test_missing_layer_types_raises(self):
        with pytest.raises(ValueError, match="layer_types"):
            make_model(layer_types=None)

    def test_layer_types_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="layer_types"):
            make_model(layer_types=["sliding_attention", "full_attention"])

    def test_missing_rope_parameters_raises(self):
        with pytest.raises(ValueError, match="rope_parameters"):
            make_model(rope_parameters=None)

    def test_paged_attention_rejected(self):
        # Paged init forces packed QKV, which the standalone-RoPE graph cannot feed.
        # cuda+fp16 is a valid paged EP config, so only Spark's own rejection can fire.
        with pytest.raises(NotImplementedError, match="Spark2_5"):
            Spark2_5Model(
                make_config(),
                ir.DataType.FLOAT16,
                ir.DataType.FLOAT16,
                "cuda",
                None,
                {"use_paged_attention": True},
            )

    def test_unsupported_rope_type_raises(self):
        cfg = make_config()
        cfg.rope_parameters["sliding_attention"]["rope_type"] = "yarn"
        with pytest.raises(NotImplementedError, match="yarn"):
            Spark2_5Model(cfg, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})


def reference_cos_sin(positions, head_dim, theta, partial):
    """Mirror modeling_spark.compute_rope_cos_sin (fp32, rotate_half layout)."""
    rope_dim = int(head_dim * partial)
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    freqs = np.outer(positions.astype(np.float32), inv_freq)
    freqs = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(freqs), np.sin(freqs)


class TestSpark2_5RopeCaches:  # noqa: N801
    def test_cache_parity_both_types(self):
        m = make_model()
        pos = np.arange(16)
        # Base stores half-width caches: global (M, rotary_dim//2=2), local (M, head_dim//2=8).
        for name, theta, partial, cols in (
            ("global", 5000000.0, 0.25, 2),
            ("local", 10000.0, 1.0, 8),
        ):
            cos_name = getattr(m, f"cos_cache_{name}_name")
            sin_name = getattr(m, f"sin_cache_{name}_name")
            cos = m.values[cos_name].const_value.numpy()
            sin = m.values[sin_name].const_value.numpy()
            assert cos.shape == (m.rope_attrs["cache_length"], cols)
            assert sin.shape == (m.rope_attrs["cache_length"], cols)
            ref_cos, ref_sin = reference_cos_sin(pos, 16, theta, partial)
            np.testing.assert_allclose(cos[:16], ref_cos[:, :cols], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sin[:16], ref_sin[:, :cols], rtol=1e-5, atol=1e-5)

    def test_selector_switches_by_window(self):
        m = make_model()
        m.window_size = -1
        assert m.make_rotary_embedding_caches() == ("cos_cache_global", "sin_cache_global")
        assert m.rope_attrs["rotary_embedding_dim"] == 4
        assert m.rope_attrs["partial_rotary_factor"] == 0.25
        m.window_size = 8
        assert m.make_rotary_embedding_caches() == ("cos_cache_local", "sin_cache_local")
        assert m.rope_attrs["rotary_embedding_dim"] == 0  # 0 means full rotary (base convention)
        assert m.rope_attrs["partial_rotary_factor"] == 1.0


def write_tiny_checkpoint(path, cfg=None):
    """Random-weight Spark checkpoint in HF layout (tensor names verified from
    XHToken/Spark-X2.5-1.7B/model.safetensors.index.json). Also ships a remote-code
    config class and gpt2 tokenizer files so the CLI's AutoConfig/AutoTokenizer work."""
    cfg = cfg or make_config()
    h, inter, v = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    g = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.02

    tensors = {"model.embedding.weight": rand(v, h), "model.norm.weight": torch.ones(h)}
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = torch.ones(h)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(h)
        tensors[p + "self_attn.q_k_v_proj.weight"] = rand(q_dim + 2 * kv_dim, h)
        tensors[p + "self_attn.out_proj.weight"] = rand(h, q_dim)
        if cfg.attention_bias:
            tensors[p + "self_attn.q_k_v_proj.bias"] = rand(q_dim + 2 * kv_dim)
            tensors[p + "self_attn.out_proj.bias"] = rand(h)
        if cfg.headwise_attn_output_gate:
            tensors[p + "self_attn.g_proj.weight"] = rand(cfg.num_attention_heads, h)
            if cfg.attention_bias:
                tensors[p + "self_attn.g_proj.bias"] = rand(cfg.num_attention_heads)
        tensors[p + "mlp.gate_proj.weight"] = rand(inter, h)
        tensors[p + "mlp.up_proj.weight"] = rand(inter, h)
        tensors[p + "mlp.down_proj.weight"] = rand(h, inter)
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    # transformers has no spark2_5 config mapping; AutoConfig needs remote code (hf_remote=true).
    (path / "config.json").write_text(
        json.dumps({**vars(cfg), "auto_map": {"AutoConfig": "configuration_spark.Spark2_5Config"}})
    )
    (path / "configuration_spark.py").write_text(
        "from transformers import PretrainedConfig\n\n\nclass Spark2_5Config(PretrainedConfig):\n"
        '    model_type = "spark2_5"\n'
    )
    tokenizer_src = REPO / "test" / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32"
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
        shutil.copyfile(tokenizer_src / name, path / name)
    return tensors


class TestSpark2_5LoadWeights:  # noqa: N801
    def test_module_tree(self, tmp_path):
        tensors = write_tiny_checkpoint(tmp_path / "ckpt")
        m = make_model()
        m.model_name_or_path = str(tmp_path / "ckpt")
        weights = m.load_weights(str(tmp_path / "ckpt"))
        assert weights.model.embed_tokens.weight.shape == (96, 64)
        layer = weights.model.layers[0]
        assert layer.__class__.__name__.endswith("DecoderLayer")
        assert layer.self_attn.qkv_proj.weight.shape == (4 * 16 + 2 * 2 * 16, 64)
        assert layer.self_attn.g_proj.weight.shape == (4, 64)
        assert layer.self_attn.out_proj.weight.shape == (64, 64)
        assert torch.equal(weights.lm_head.weight, weights.model.embed_tokens.weight)
        assert torch.equal(layer.self_attn.qkv_proj.weight, tensors["model.layers.0.self_attn.q_k_v_proj.weight"])

    def test_no_gate_variant(self, tmp_path):
        write_tiny_checkpoint(tmp_path / "ckpt", make_config(headwise_attn_output_gate=False))
        m = make_model(headwise_attn_output_gate=False)
        weights = m.load_weights(str(tmp_path / "ckpt"))
        assert weights.model.layers[0].self_attn.g_proj is None

    def test_adapter_path_rejected(self, tmp_path):
        ckpt = tmp_path / "ckpt"
        write_tiny_checkpoint(ckpt)
        m = Spark2_5Model(
            make_config(), ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {"adapter_path": "some/adapter"}
        )
        m.model_name_or_path = str(ckpt)
        with pytest.raises(ValueError, match="merge"):
            m.load_weights(str(ckpt))

    def test_hf_name_downloads_checkpoint(self, tmp_path, monkeypatch):
        # `-m` leaves input_path empty; the loader must fetch the repo the config
        # came from (lfm2.py load_lfm2_audio_checkpoint pattern), not glob cwd.
        tensors = write_tiny_checkpoint(tmp_path / "ckpt")
        m = make_model()
        m.model_name_or_path = "XHToken/Spark-X2.5-1.7B"
        calls = []

        def fake_snapshot(repo, **kwargs):
            calls.append((repo, kwargs))
            return str(tmp_path / "ckpt")

        monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
        weights = m.load_weights("")
        assert calls and calls[0][0] == "XHToken/Spark-X2.5-1.7B"
        assert torch.equal(weights.model.embed_tokens.weight, tensors["model.embedding.weight"])


class TestSpark2_5Graph:  # noqa: N801
    def _build(self, tmp_path, **overrides):
        ckpt = tmp_path / "ckpt"
        write_tiny_checkpoint(ckpt, make_config(**overrides))
        m = make_model(**overrides)
        m.model_name_or_path = str(ckpt)
        m.make_model(str(ckpt))
        return m

    def test_gate_nodes_per_layer(self, tmp_path):
        m = self._build(tmp_path)
        ops = {(n.name, n.op_type) for n in m.model.graph}
        for i in range(4):
            p = f"/model/layers.{i}/attn"
            assert (f"{p}/g_proj/MatMul", "MatMul") in ops
            assert (f"{p}/gate/Sigmoid", "Sigmoid") in ops
            assert (f"{p}/gate/Mul", "Mul") in ops

    def test_no_gate_variant(self, tmp_path):
        m = self._build(tmp_path, headwise_attn_output_gate=False)
        names = {n.name for n in m.model.graph}
        assert not any("gate/Sigmoid" in n for n in names)

    def test_gqa_window_attrs(self, tmp_path):
        m = self._build(tmp_path)
        gqa = [n for n in m.model.graph if n.op_type == "GroupQueryAttention"]
        assert len(gqa) == 4
        windows = [n.attributes["local_window_size"].value for n in gqa]
        assert windows == [8, 8, 8, -1]

    def test_layer_limited_export(self, tmp_path):
        # 4-layer checkpoint exported with num_hidden_layers=2: extra layers must be skipped.
        ckpt = tmp_path / "ckpt"
        write_tiny_checkpoint(ckpt)
        m = Spark2_5Model(make_config(), ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {"num_hidden_layers": 2})
        m.model_name_or_path = str(ckpt)
        assert len(m.load_weights(str(ckpt)).model.layers) == 2
        m.make_model(str(ckpt))
        assert len([n for n in m.model.graph if n.op_type == "GroupQueryAttention"]) == 2

    def test_gate_bias_add(self, tmp_path):
        m = self._build(tmp_path, attention_bias=True)
        nodes = {n.name: n for n in m.model.graph}
        for i in range(4):
            p = f"/model/layers.{i}/attn"
            assert nodes[f"{p}/g_proj/Add"].op_type == "Add"
            # Bias Add must feed the gate Reshape (MatMul -> Add -> Reshape -> Sigmoid).
            assert nodes[f"{p}/g_proj/Reshape"].inputs[0].name == f"{p}/g_proj/Add/output_0"


class TestSpark2_5EndToEnd:  # noqa: N801
    def test_cli_build(self, tmp_path):
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "out"
        write_tiny_checkpoint(ckpt)
        result = subprocess.run(
            [
                sys.executable,
                str(REPO / "src" / "python" / "py" / "models" / "builder.py"),
                "-i",
                str(ckpt),
                "-o",
                str(out),
                "-p",
                "fp32",
                "-e",
                "cpu",
                # spark2_5 is not in transformers' config mapping; use the fixture's remote code.
                "--extra_options",
                "hf_remote=true",
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO),
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        config = json.loads((out / "genai_config.json").read_text())
        assert config["model"]["type"] == "spark2_5"
        assert config["model"]["decoder"]["sliding_window"]["layers"] == [0, 1, 2]
        assert config["model"]["decoder"]["sliding_window"]["window_size"] == 8
        assert (out / "model.onnx").exists() or any(out.glob("*.onnx"))


ort = pytest.importorskip("onnxruntime")


def rms_norm(x, w, eps=1e-6):
    xf = x.float()
    return (w.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)


def rope_rotate(x, cos, sin):
    # x [B,H,S,D]; cos/sin [S,rope_dim] (duplicated halves layout)
    rd = cos.shape[-1]
    xf = x.float()
    c, s = cos[None, None], sin[None, None]
    if xf.shape[-1] > rd:
        rot, pas = xf[..., :rd], xf[..., rd:]
        x1, x2 = rot[..., : rd // 2], rot[..., rd // 2 :]
        out = rot * c + torch.cat((-x2, x1), dim=-1) * s
        return torch.cat([out, pas], dim=-1).to(x.dtype)
    x1, x2 = xf[..., : xf.shape[-1] // 2], xf[..., xf.shape[-1] // 2 :]
    return (xf * c + torch.cat((-x2, x1), dim=-1) * s).to(x.dtype)


def reference_forward(tensors, cfg, ids, past=None):
    """Eager fp32 reference mirroring modeling_spark.py; past = list of (k,v) [B,Hkv,S,D]."""
    nh, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    x = torch.nn.functional.embedding(torch.tensor([ids]), tensors["model.embedding.weight"])
    seq_len = len(ids)
    offset = past[0][0].shape[2] if past else 0
    pos = torch.arange(offset, offset + seq_len)
    new_past = []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        local = cfg.layer_types[i] == "sliding_attention"
        rope = cfg.rope_parameters["sliding_attention" if local else "full_attention"]
        theta, partial = rope["rope_theta"], rope.get("partial_rotary_factor", 1.0)
        ref_cos, ref_sin = reference_cos_sin(pos.numpy(), d, theta, partial)
        cos, sin = torch.from_numpy(ref_cos), torch.from_numpy(ref_sin)
        residual = x
        xn = rms_norm(x, tensors[p + "input_layernorm.weight"])
        qkv = xn @ tensors[p + "self_attn.q_k_v_proj.weight"].T
        q, k, v = qkv.split([nh * d, nkv * d, nkv * d], dim=-1)
        q = q.view(1, seq_len, nh, d).transpose(1, 2)
        k = k.view(1, seq_len, nkv, d).transpose(1, 2)
        v = v.view(1, seq_len, nkv, d).transpose(1, 2)
        q, k = rope_rotate(q, cos, sin), rope_rotate(k, cos, sin)
        if past:
            k = torch.cat([past[i][0], k], dim=2)
            v = torch.cat([past[i][1], v], dim=2)
        new_past.append((k, v))
        rep = nh // nkv
        kr, vr = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        scores = (q @ kr.transpose(2, 3)) * (d**-0.5)
        total = k.shape[2]
        qpos = torch.arange(offset, offset + seq_len)[:, None]
        kpos = torch.arange(total)[None, :]
        mask = kpos > qpos
        if local:
            # HF sliding_window_overlay keeps kv_idx > q_idx - window.
            mask = mask | (kpos < qpos - cfg.sliding_window + 1)
        scores = scores.masked_fill(mask[None, None], float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ vr
        if cfg.headwise_attn_output_gate:
            gate = torch.sigmoid((xn @ tensors[p + "self_attn.g_proj.weight"].T).float())
            attn = attn * gate.view(1, seq_len, nh, 1).transpose(1, 2).to(attn.dtype)
        attn = attn.transpose(1, 2).reshape(1, seq_len, nh * d)
        x = residual + attn @ tensors[p + "self_attn.out_proj.weight"].T
        residual = x
        xn = rms_norm(x, tensors[p + "post_attention_layernorm.weight"])
        gate_out = torch.nn.functional.gelu(xn @ tensors[p + "mlp.gate_proj.weight"].T)
        up = xn @ tensors[p + "mlp.up_proj.weight"].T
        x = residual + (gate_out * up) @ tensors[p + "mlp.down_proj.weight"].T
    x = rms_norm(x, tensors["model.norm.weight"])
    logits = x @ tensors["model.embedding.weight"].T
    return logits[0], new_past


class TestSpark2_5Parity:  # noqa: N801
    """fp32 CPU parity vs eager reference. Exported with windowed_kv_cache=false:
    the default CPU export gives sliding layers window-sized caches with kernel-side
    compaction (sliding_window_cache=1), which a concat-cache harness cannot drive.
    Disabling it keeps full concat caches and the local_window_size masking intact."""

    def _export(self, tmp_path):
        ckpt, out = tmp_path / "ckpt", tmp_path / "out"
        tensors = write_tiny_checkpoint(ckpt)
        cfg = make_config()
        subprocess.run(
            [
                sys.executable,
                str(REPO / "src" / "python" / "py" / "models" / "builder.py"),
                "-i",
                str(ckpt),
                "-o",
                str(out),
                "-p",
                "fp32",
                "-e",
                "cpu",
                "--extra_options",
                "hf_remote=true",
                "windowed_kv_cache=false",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )
        onnx_path = next(out.glob("*.onnx"))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = {i.name for i in sess.get_inputs()}
        out_names = {o.name for o in sess.get_outputs()}
        assert {"input_ids", "attention_mask", "position_ids"} <= in_names
        assert "logits" in out_names
        for i in range(cfg.num_hidden_layers):
            for kind in ("key", "value"):
                assert f"past_key_values.{i}.{kind}" in in_names
                # genai_config.json outputs: present.%d.key/value (base.py make_cache_names).
                assert f"present.{i}.{kind}" in out_names
        assert len([n for n in in_names if n.startswith("past_key_values.")]) == 2 * cfg.num_hidden_layers
        return tensors, cfg, sess

    def _run_ort(self, sess, cfg, token_ids, past, offset):
        total = offset + len(token_ids)
        feeds = {
            "input_ids": np.array([token_ids], dtype=np.int64),
            "position_ids": np.arange(offset, total, dtype=np.int64)[None],
            "attention_mask": np.ones((1, total), dtype=np.int64),
        }
        for i in range(cfg.num_hidden_layers):
            for kind, arr in (("key", past[i][0] if past else None), ("value", past[i][1] if past else None)):
                feeds[f"past_key_values.{i}.{kind}"] = (
                    arr.numpy().astype(np.float32)
                    if arr is not None
                    else np.zeros((1, cfg.num_key_value_heads, 0, cfg.head_dim), dtype=np.float32)
                )
        outs = sess.run(None, feeds)
        res = dict(zip([o.name for o in sess.get_outputs()], outs, strict=True))
        new = [
            (torch.from_numpy(res[f"present.{i}.key"]), torch.from_numpy(res[f"present.{i}.value"]))
            for i in range(cfg.num_hidden_layers)
        ]
        return res["logits"], new

    def _check_parity(self, tmp_path, ids, decode_steps=3):
        tensors, cfg, sess = self._export(tmp_path)
        ref_logits, ref_past = reference_forward(tensors, cfg, ids)
        logits, past = self._run_ort(sess, cfg, ids, None, 0)
        np.testing.assert_allclose(logits[0], ref_logits.numpy(), rtol=1e-5, atol=1e-5)
        for i in range(cfg.num_hidden_layers):
            for j in range(2):
                np.testing.assert_allclose(past[i][j].numpy(), ref_past[i][j].numpy(), rtol=1e-5, atol=1e-5)
        offset = len(ids)
        for _ in range(decode_steps):
            nxt = int(ref_logits[-1].argmax())
            assert int(logits[0, -1].argmax()) == nxt
            ref_logits, ref_past = reference_forward(tensors, cfg, [nxt], past=ref_past)
            logits, past = self._run_ort(sess, cfg, [nxt], past, offset)
            np.testing.assert_allclose(logits[0, -1], ref_logits[-1].numpy(), rtol=1e-5, atol=1e-5)
            for i in range(cfg.num_hidden_layers):
                for j in range(2):
                    np.testing.assert_allclose(past[i][j].numpy(), ref_past[i][j].numpy(), rtol=1e-5, atol=1e-5)
            offset += 1

    def test_prefill_and_decode_parity(self, tmp_path):
        self._check_parity(tmp_path, [0, 5, 9, 3, 12])

    def test_sliding_window_truncation_parity(self, tmp_path):
        # 12 prefill + 3 decode = 15 positions > window 8, so sliding layers drop keys.
        self._check_parity(tmp_path, [0, 5, 9, 3, 12, 7, 21, 4, 18, 6, 30, 11])
