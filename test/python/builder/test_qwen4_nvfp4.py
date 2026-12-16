import json
from types import SimpleNamespace

import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from quantization import QuantConfig
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig

from models.builders.base import Model
from models.builders.qwen4 import Qwen4ExpEngramModel, Qwen4ExpModel, Qwen4ExpMTPTextModel, Qwen4ExpTextModel
from models.loaders.modelopt import ModeloptModel
from models.loaders.quant_model import QuantModel
from models.loaders.qwen import Qwen4ExpMTPModel
from models.loaders.qwen4 import Qwen4ModeloptModel


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "qwen4_exp",
        "vision_config": {
            "hidden_size": 16,
            "intermediate_size": 16,
            "out_hidden_size": 16,
            "num_heads": 2,
            "num_position_embeddings": 16,
            "depth": 1,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
        },
        "text_config": {
            "num_hidden_layers": 2,
            "num_experts": 2,
            "ple_layer_ids": [2],
            "eos_token_id": 0,
            "split_ngram_parts": 2,
            "mtp_num_hidden_layers": 1,
        },
    }
    tensors = {}

    def dense(prefix, rows=16, columns=16):
        tensors[f"{prefix}.weight"] = torch.ones((rows, columns), dtype=torch.bfloat16)

    def norm(prefix):
        tensors[f"{prefix}.weight"] = torch.zeros(16, dtype=torch.bfloat16)

    def hyper(prefix):
        norm(f"{prefix}.hc_norm")
        for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            dense(f"{prefix}.{name}")

    def layer(prefix, mtp=False):
        if prefix.endswith(".0") and not mtp:
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                dense(f"{prefix}.linear_attn.{name}")
            norm(f"{prefix}.linear_attn.norm")
            tensors[f"{prefix}.linear_attn.conv1d.weight"] = torch.ones((16, 1, 4))
            tensors[f"{prefix}.linear_attn.A_log"] = torch.zeros(16)
            tensors[f"{prefix}.linear_attn.dt_bias"] = torch.zeros(16)
        else:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                dense(f"{prefix}.self_attn.{name}")
            norm(f"{prefix}.self_attn.q_norm")
            norm(f"{prefix}.self_attn.k_norm")
            dense(f"{prefix}.self_attn.indexer.index_qk_proj")
            norm(f"{prefix}.self_attn.indexer.q_layernorm")
            norm(f"{prefix}.self_attn.indexer.k_layernorm")
        hyper(f"{prefix}.attn_hyper_connection")
        hyper(f"{prefix}.mlp_hyper_connection")
        dense(f"{prefix}.mlp.gate", 2)
        dense(f"{prefix}.mlp.shared_expert_gate", 1)
        for name in ("gate_proj", "up_proj", "down_proj"):
            dense(f"{prefix}.mlp.shared_expert.{name}")
        for expert_id in range(2):
            for name in ("gate_proj", "up_proj", "down_proj"):
                base = f"{prefix}.mlp.experts.{expert_id}.{name}"
                if mtp:
                    value = 1 + expert_id * 3 + ("gate_proj", "up_proj", "down_proj").index(name)
                    tensors[f"{base}.weight"] = torch.full((16, 16), value, dtype=torch.float8_e4m3fn)
                    tensors[f"{base}.weight_scale_inv"] = torch.full((1, 1), value + 1.0, dtype=torch.bfloat16)
                else:
                    tensors[f"{base}.weight"] = torch.full((16, 8), 0x21, dtype=torch.uint8)
                    tensors[f"{base}.weight_scale"] = torch.ones((16, 1), dtype=torch.float8_e4m3fn)
                    tensors[f"{base}.weight_scale_2"] = torch.tensor(0.5)

    dense("model.language_model.embed_tokens", 8)
    dense("lm_head", 8)
    hyper("model.language_model.hyper_connection_mixer")
    layer("model.language_model.layers.0")
    layer("model.language_model.layers.1")
    prefix = "model.language_model.layers.1.ple"
    for name in ("key_proj", "value_proj"):
        dense(f"{prefix}.{name}")
    for name in ("norm_key", "norm_query", "norm_conv"):
        norm(f"{prefix}.{name}")
    tensors[f"{prefix}.conv1d.weight"] = torch.ones((16, 1, 4))
    embedding = f"{prefix}.ple_embedding"
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        tensors[f"{embedding}.{name}"] = torch.arange(3, dtype=torch.int64)
    for shard_id in (1, 0):
        tensors[f"{embedding}.ngram_embedding.shard_{shard_id}.weight"] = torch.full(
            (4, 8), shard_id + 1.0, dtype=torch.float8_e4m3fn
        )
    tensors[f"{embedding}.ngram_embedding.weight_scale"] = torch.tensor([0.25], dtype=torch.bfloat16)
    layer("mtp.layers.0", mtp=True)
    hyper("mtp.hyper_connection_mixer")
    for name in ("fc_embedding", "fc_hidden"):
        dense(f"mtp.{name}")
    norm("mtp.pre_fc_norm_embedding")
    norm("mtp.pre_fc_norm_hidden")
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(tensors, tmp_path / "model.safetensors")
    return tmp_path


def load(checkpoint, num_layers=2, weights_prepacked=1):
    return QuantModel.from_pretrained(
        "modelopt",
        input_path=str(checkpoint),
        quant_attrs={"config": {}, "qmoe_weights_prepacked": weights_prepacked},
        q_size=16,
        kv_size=16,
        intermediate_size=16,
        num_layers=num_layers,
    )


@pytest.fixture
def fp8_checkpoint(checkpoint):
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_per_tensor": False,
        "act_per_tensor": False,
        "weight_block_size": [128, 128],
    }
    config_path.write_text(json.dumps(config))
    path = checkpoint / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as handle:
        tensors = {name: handle.get_tensor(name).clone() for name in list(handle.keys())}
    for offset, name in enumerate(list(tensors)):
        if ".mlp.experts." not in name or name.startswith("mtp."):
            continue
        if name.endswith((".weight_scale", ".weight_scale_2")):
            del tensors[name]
        elif name.endswith(".weight"):
            # Distinguish experts and projections when a deferred stack reads them back.
            tensors[name] = torch.arange(256).roll(offset).reshape(16, 16).to(torch.float8_e4m3fn)
            tensors[f"{name.removesuffix('.weight')}.weight_scale_inv"] = torch.tensor(
                [[(offset + 1) / 256]], dtype=torch.bfloat16
            )
    save_file(tensors, path)
    return checkpoint


def load_fp8(checkpoint):
    return QuantModel.from_pretrained(
        "fp8",
        input_path=str(checkpoint),
        quant_attrs={"config": {}},
        q_size=16,
        kv_size=16,
        intermediate_size=16,
        num_layers=2,
    )


@pytest.mark.parametrize("checkpoint_fixture,loader", [("checkpoint", load), ("fp8_checkpoint", load_fp8)])
def test_native_dense_gates_are_eligible_for_quantization(request, checkpoint_fixture, loader):
    model = loader(request.getfixturevalue(checkpoint_fixture))
    for layer in model.layers:
        assert not getattr(layer.mlp.gate, "exclude_from_quantization", False)
        assert not getattr(layer.mlp.shared_expert_gate, "exclude_from_quantization", False)
        if layer.linear_attn is not None:
            assert not getattr(layer.linear_attn.in_proj_a, "exclude_from_quantization", False)
            assert not getattr(layer.linear_attn.in_proj_b, "exclude_from_quantization", False)


def test_official_fp8_loader_preserves_native_tensors(fp8_checkpoint, monkeypatch):
    def reject_dequantization(*args, **kwargs):
        pytest.fail("Native FP8 loading must not call dequantization")

    monkeypatch.setattr(ModeloptModel, "dequantize_tensor", reject_dequantization)
    model = load_fp8(fp8_checkpoint)
    mtp = Qwen4ExpMTPModel.from_pretrained(
        "fp8",
        str(fp8_checkpoint),
        str(fp8_checkpoint),
        None,
        preserve_quantization=True,
        load_quantized_model=lambda _: model,
    )
    with safe_open(fp8_checkpoint / "model.safetensors", framework="pt", device="cpu") as source:
        for prefix, layers in (("model.language_model", model.layers), ("mtp", mtp.layers)):
            for layer_id, layer in enumerate(layers):
                assert layer.mlp.experts.quant_type == "fp8_block"
                for expert_id in range(2):
                    for name in ("gate_proj", "up_proj", "down_proj"):
                        projection = getattr(getattr(layer.mlp.experts, str(expert_id)), name)
                        base = f"{prefix}.layers.{layer_id}.mlp.experts.{expert_id}.{name}"
                        for attribute in ("weight", "weight_scale_inv"):
                            actual = getattr(projection, attribute)
                            expected = source.get_tensor(f"{base}.{attribute}")
                            assert actual.dtype == expected.dtype
                            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert model.layers[0].linear_attn.in_proj_a.weight.dtype == torch.bfloat16
    assert model.layers[1].self_attn.q_proj.weight.dtype == torch.bfloat16
    assert model.layers[1].ple.ple_embedding.ngram_embedding.weight_scale.dtype == torch.bfloat16
    assert model.handles == {}


@pytest.mark.parametrize("builder_class", [Qwen4ExpTextModel, Qwen4ExpMTPTextModel])
@pytest.mark.parametrize("ep", ["cuda", "webgpu"])
@pytest.mark.parametrize("external", [False, True])
def test_official_fp8_serialized_experts_preserve_bits(fp8_checkpoint, builder_class, ep, external, tmp_path):
    loader = load_fp8(fp8_checkpoint)
    layer = loader.layers[0] if builder_class is Qwen4ExpTextModel else loader.load_mtp().layers[0]
    builder = object.__new__(builder_class)
    builder.ep = ep
    builder.moe_attrs = {"num_experts": 2}
    builder.values = {}
    builder.model = ir.Model(ir.Graph([], [], nodes=[], opset_imports={"": 21, "com.microsoft": 1}), ir_version=10)
    builder.make_moe_preprocessing(0, layer.mlp, "hidden")
    names = builder.make_moe_expert_names(0)
    if external:
        path = tmp_path / "experts.onnx"
        builder.save_onnx_model(builder.model, path)
        # The first save must restore the deferred initializers for the next export.
        for name in (names["gate_up_weight"], builder.moe_attrs["up_projection_names"][0], names["down_weight"]):
            weight = builder.model.graph.initializers[name].const_value
            if not isinstance(weight, ir.LazyTensor) or weight.cache:
                pytest.fail(f"{name} retained a stacked copy of the experts")
        builder.save_onnx_model(builder.model, path)
        proto = onnx.load(path)
    else:
        proto = ir.to_proto(builder.model)
    initializers = {tensor.name: tensor for tensor in proto.graph.initializer}
    for name, weight_name, scale_name in (
        ("gate_proj", names["gate_up_weight"], names["gate_up_scales"]),
        ("up_proj", *builder.moe_attrs["up_projection_names"]),
        ("down_proj", names["down_weight"], names["down_scales"]),
    ):
        for attribute, initializer_name in (("weight", weight_name), ("weight_scale_inv", scale_name)):
            expected = torch.stack(
                [getattr(getattr(getattr(layer.mlp.experts, str(index)), name), attribute) for index in range(2)]
            )
            actual = initializers[initializer_name]
            if attribute == "weight_scale_inv" and ep == "webgpu":
                expected = expected.float()
            assert actual.data_type == (17 if attribute == "weight" else 1 if ep == "webgpu" else 16)
            assert list(actual.dims) == list(expected.shape)
            assert actual.raw_data == expected.view(torch.uint8).numpy().tobytes()


def test_official_fp8_rejects_dequantization(fp8_checkpoint):
    loader = load_fp8(fp8_checkpoint)
    with pytest.raises(ValueError, match="must not dequantize"):
        loader.dequantize_tensor(None, None, None, "test.weight")


def test_official_fp8_repository_uses_shared_cache(fp8_checkpoint, monkeypatch):
    calls = []
    download_options = {}

    def download(**kwargs):
        download_options.update(kwargs)
        return str(fp8_checkpoint)

    monkeypatch.setattr("models.builders.qwen4.model.snapshot_download", download)
    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = True
    wrapper.decoder = SimpleNamespace(
        quant_type="fp8",
        model_name_or_path="Qwen/Qwen3.8-Flash-Next-FP8",
        cache_dir="/home/kvaishnavi/cache_dir",
        hf_token=False,
        make_model=lambda path: calls.append(("decoder", path)),
    )
    wrapper.mtp = SimpleNamespace(make_model=lambda path: calls.append(("mtp", path)))
    wrapper.make_model("")
    assert download_options["cache_dir"] == "/home/kvaishnavi/cache_dir"
    assert download_options["repo_id"] == "Qwen/Qwen3.8-Flash-Next-FP8"
    assert download_options["allow_patterns"] == ["*.json", "*.safetensors"]
    assert calls == [("decoder", str(fp8_checkpoint)), ("mtp", str(fp8_checkpoint))]
    assert wrapper.input_path == str(fp8_checkpoint)


@pytest.mark.parametrize("io_dtype", [ir.DataType.FLOAT16, ir.DataType.BFLOAT16, ir.DataType.FLOAT])
@pytest.mark.parametrize("checkpoint_fixture", ["checkpoint", "fp8_checkpoint"])
@pytest.mark.parametrize("scale_dtype", [None, ir.DataType.FLOAT, ir.DataType.FLOAT16])
def test_native_engram_preserves_or_widens_bf16_scale(request, checkpoint_fixture, tmp_path, io_dtype, scale_dtype):
    checkpoint_path = request.getfixturevalue(checkpoint_fixture)
    loader = load_fp8(checkpoint_path) if checkpoint_fixture == "fp8_checkpoint" else load(checkpoint_path)
    embedding = loader.layers[1].ple.ple_embedding
    embedding.layer_multipliers = torch.tensor([0, 1], dtype=torch.int64)
    embedding.ngram_heads_vocab_sizes = torch.tensor([8], dtype=torch.int64)
    embedding.ngram_heads_offsets = torch.tensor([0], dtype=torch.int64)
    config = SimpleNamespace(
        ngram_size=2,
        heads_per_ngram=1,
        ple_embed_dim=8,
        ple_layer_ids=[2],
    )
    builder = Qwen4ExpEngramModel(SimpleNamespace(ple_embedding=embedding), config, io_dtype, scale_dtype=scale_dtype)
    proto = ir.to_proto(builder.model)
    initializers = {tensor.name: tensor for tensor in proto.graph.initializer}
    scale = initializers["model.ple.ngram_embedding.weight_scale"]
    expected_tensor = embedding.ngram_embedding.weight_scale
    expected_dtype = ir.DataType.BFLOAT16
    if scale_dtype == ir.DataType.FLOAT:
        expected_tensor = expected_tensor.float()
        expected_dtype = ir.DataType.FLOAT
    elif scale_dtype == ir.DataType.FLOAT16:
        expected_tensor = expected_tensor.half()
        expected_dtype = ir.DataType.FLOAT16
    expected_scale = expected_tensor.view(torch.uint8).numpy().tobytes()
    assert scale.data_type == int(expected_dtype)
    assert scale.raw_data == expected_scale
    assert embedding.ngram_embedding.weight_scale.dtype == torch.bfloat16
    weight = initializers["model.ple.ngram_embedding.weight"]
    assert weight.data_type == 17
    assert weight.raw_data == embedding.ngram_embedding.weight.view(torch.uint8).numpy().tobytes()
    casts = [node for node in proto.graph.node if node.op_type == "Cast"]
    assert len(casts) == int(io_dtype != expected_dtype)
    if casts:
        assert casts[0].input[0] == "/model/ple/ngram_embedding/GatherBlockQuantized/output_0"
        assert next(attribute.i for attribute in casts[0].attribute if attribute.name == "to") == int(io_dtype)
    builder.save_model(tmp_path)
    onnx.checker.check_model(str(tmp_path / "engram.onnx"), check_custom_domain=False)
    saved = onnx.load(tmp_path / "engram.onnx")
    saved_scale = next(
        value for value in saved.graph.initializer if value.name == "model.ple.ngram_embedding.weight_scale"
    )
    assert saved_scale.data_type == int(expected_dtype)
    assert saved_scale.raw_data == expected_scale


@pytest.mark.skipif("CUDAExecutionProvider" not in ort.get_available_providers(), reason="Requires CUDA")
@pytest.mark.parametrize("checkpoint_fixture", ["checkpoint", "fp8_checkpoint"])
def test_engram_cuda_session_runs_annotated_lookup_on_cpu(request, checkpoint_fixture, tmp_path):
    checkpoint_path = request.getfixturevalue(checkpoint_fixture)
    loader = load_fp8(checkpoint_path) if checkpoint_fixture == "fp8_checkpoint" else load(checkpoint_path)
    embedding = loader.layers[1].ple.ple_embedding
    embedding.layer_multipliers = torch.tensor([0, 1], dtype=torch.int64)
    embedding.ngram_heads_vocab_sizes = torch.tensor([8], dtype=torch.int64)
    embedding.ngram_heads_offsets = torch.tensor([0], dtype=torch.int64)
    config = SimpleNamespace(ngram_size=2, heads_per_ngram=1, ple_embed_dim=8, ple_layer_ids=[2])
    model = Qwen4ExpEngramModel(
        SimpleNamespace(ple_embedding=embedding), config, ir.DataType.FLOAT16, scale_dtype=ir.DataType.FLOAT
    )
    model.save_model(tmp_path)
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(tmp_path / "engram_cpu_lookup")
    options.add_session_config_entry("session.layer_assignment_settings", "cpu(=cpu_embedding)")
    mixed = ort.InferenceSession(
        str(tmp_path / "engram.onnx"), sess_options=options, providers=["CUDAExecutionProvider"]
    )
    cpu = ort.InferenceSession(str(tmp_path / "engram.onnx"), providers=["CPUExecutionProvider"])
    feeds = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.int64).numpy(),
        "past.1.ple_tokens": torch.tensor([[0]], dtype=torch.int64).numpy(),
    }
    actual = mixed.run(None, feeds)
    expected = cpu.run(None, feeds)
    for actual_output, expected_output in zip(actual, expected, strict=True):
        assert (actual_output == expected_output).all()
    with open(mixed.end_profiling()) as profile_file:
        profile = json.load(profile_file)
    lookup_events = [event for event in profile if event.get("args", {}).get("op_name") == "GatherBlockQuantized"]
    assert lookup_events
    assert all(event["args"]["provider"] == "CPUExecutionProvider" for event in lookup_events)
    assert any(
        event.get("args", {}).get("op_name") == "NGramHashMapping"
        and event["args"].get("provider") == "CUDAExecutionProvider"
        for event in profile
    )


def test_nvfp4_dispatch_and_qwen4_surface(checkpoint):
    model = load(checkpoint)
    assert isinstance(model, Qwen4ModeloptModel)
    assert model.modules() == [model.embedding, *model.layers, model.lm_head]
    assert model.layers[0].mlp.experts.quant_type == "nvfp4"
    assert model.layers[0].mlp.experts.weights_prepacked == 1
    assert model.layers[0].mlp.experts.gate_up_qweight.shape == (2, 16, 16)
    assert model.layers[0].mlp.experts.gate_up_global_scales.tolist() == [0.5, 0.5]
    assert model.layers[0].attn_hyper_connection.input_mix_weight_down.out_features == 16
    assert model.layers[1].self_attn.indexer.index_qk_proj.weight.dtype == torch.bfloat16
    assert model.model.language_model.layers is model.layers
    assert model.handles == {}


def test_official_fp8_dispatch(checkpoint, monkeypatch):
    calls = []

    def load_native(quant_type, **kwargs):
        calls.append(quant_type)
        return kwargs["input_path"]

    monkeypatch.setattr("models.loaders.quant_model.Qwen4ModeloptModel", load_native)
    assert QuantModel.from_pretrained("fp8", input_path=str(checkpoint)) == str(checkpoint)
    assert calls == ["fp8"]


@pytest.mark.parametrize(
    "provider,capability,available,hip,expected_mode",
    [
        ("cuda", (7, 5), True, None, 0),
        ("cuda", (8, 0), True, None, 1),
        ("cuda", (8, 9), True, None, 1),
        ("cuda", (9, 0), True, None, 1),
        ("cuda", (12, 0), True, None, 1),
        ("cuda", (12, 1), True, None, 1),
        ("cuda", (8, 0), False, None, 0),
        ("cuda", (8, 0), True, "6.0", 0),
        ("cpu", (8, 0), True, None, 0),
        ("webgpu", (8, 0), True, None, 0),
        ("dml", (8, 0), True, None, 0),
        ("trt-rtx", (8, 0), True, None, 0),
    ],
)
def test_nvfp4_loader_uses_builder_hardware_packing_policy(
    checkpoint, monkeypatch, provider, capability, available, hip, expected_mode
):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    queried_devices = []

    def get_capability(device):
        queried_devices.append(device)
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
        max_position_embeddings=128,
        architectures=["LlamaForCausalLM"],
    )
    builder = Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, provider, "", {})
    expected_mode = -1 if provider == "cuda" and hip is None else 0
    assert builder.quant_attrs["qmoe_weights_prepacked"] == expected_mode
    assert builder.quant_config.moe.weights_prepacked == expected_mode
    assert queried_devices == []

    model = load(checkpoint, weights_prepacked=builder.quant_attrs["qmoe_weights_prepacked"])
    assert all(layer.mlp.experts.weights_prepacked == 0 for layer in model.layers)


@pytest.mark.parametrize("weights_prepacked", [None, -1, 0, 1])
def test_nvfp4_experts_preserve_checkpoint_codes_and_scales(weights_prepacked):
    loader = object.__new__(Qwen4ModeloptModel)
    loader.quant_type = "modelopt"
    loader.quant_attrs = {"qmoe_weights_prepacked": int(weights_prepacked == 1)}
    experts = []
    for expert_id in range(2):
        projections = {}
        for projection_id, name in enumerate(("gate_proj", "up_proj", "down_proj")):
            rows, packed_columns = (32, 8) if name == "down_proj" else (16, 16)
            projections[name] = SimpleNamespace(
                weight=(
                    torch.arange(rows * packed_columns).reshape(rows, packed_columns)
                    + expert_id * 53
                    + projection_id * 37
                ).to(torch.uint8),
                weight_scale=torch.arange(1, 33).reshape(rows, packed_columns // 8).to(torch.float8_e4m3fn),
                weight_scale_2=torch.tensor(0.5 + expert_id),
            )
        experts.append(SimpleNamespace(**projections))

    prepared = loader.prepare_qmoe_experts(experts)
    assert prepared.weights_prepacked == int(weights_prepacked == 1)
    assert prepared.gate_up_qweight.dtype == prepared.down_qweight.dtype == torch.uint8
    for expert_id, expert in enumerate(experts):
        if weights_prepacked == 1:
            fused_weight = prepared.gate_up_qweight[expert_id].reshape(32, 16)
            assert torch.equal(fused_weight[0::2], expert.gate_proj.weight)
            assert torch.equal(fused_weight[1::2], expert.up_proj.weight)
            assert torch.equal(prepared.down_qweight[expert_id].reshape(32, 8), expert.down_proj.weight)
        else:
            fused_weight = prepared.gate_up_qweight[expert_id]
            fused_codes = torch.stack((fused_weight & 15, fused_weight >> 4), dim=-1).reshape(32, 32).T
            for rows, projection in ((fused_codes[0::2], expert.gate_proj), (fused_codes[1::2], expert.up_proj)):
                expected = torch.stack((projection.weight & 15, projection.weight >> 4), dim=-1).reshape(16, 32)
                assert torch.equal(rows, expected)
            down_weight = prepared.down_qweight[expert_id]
            down_codes = torch.stack((down_weight & 15, down_weight >> 4), dim=-1).reshape(16, 32).T
            expected = torch.stack((expert.down_proj.weight & 15, expert.down_proj.weight >> 4), dim=-1).reshape(32, 16)
            assert torch.equal(down_codes, expected)
        fused_scales = prepared.gate_up_scales[expert_id].reshape(32, 2)
        assert torch.equal(fused_scales[0::2], expert.gate_proj.weight_scale.view(torch.uint8))
        assert torch.equal(fused_scales[1::2], expert.up_proj.weight_scale.view(torch.uint8))
        assert torch.equal(prepared.down_scales[expert_id], expert.down_proj.weight_scale.view(torch.uint8))
    assert prepared.gate_up_global_scales.tolist() == prepared.down_global_scales.tolist() == [0.5, 1.5]

    builder = object.__new__(Model)
    builder.ep = "cuda"
    builder.io_dtype = ir.DataType.FLOAT16
    builder.moe_attrs = {
        "op_type": "QMoE",
        "quant_type": "nvfp4",
        "num_experts": 2,
        "weights_prepacked": 1,
        "expert_weight_bits": 4,
        "top_k": 1,
        "normalize_routing_weights": True,
        "activation_type": "swiglu",
        "activation_alpha": 1.702,
        "activation_beta": 1.0,
        "swiglu_fusion": 1,
        "swiglu_limit": 7.0,
        "use_sparse_mixer": False,
    }
    initializers = {}
    builder.make_initializer = lambda tensor, name, **kwargs: initializers.setdefault(name, tensor)
    prepared.weights_prepacked = weights_prepacked
    builder.make_moe_expert_initializers(0, prepared)
    names = builder.make_moe_expert_names(0)
    assert torch.equal(initializers[names["gate_up_weight"]], prepared.gate_up_qweight)
    assert torch.equal(initializers[names["down_weight"]], prepared.down_qweight)
    recorded = {}
    builder.make_node = lambda op_type, **kwargs: recorded.update(op_type=op_type, **kwargs)
    builder.make_value = lambda *args, **kwargs: None
    builder.make_hidden_state_shape = lambda: ["batch", "sequence", 16]
    builder.make_moe_op(
        "/model/layers.0/moe/QMoE",
        root_input="hidden",
        router_probs="router",
        weight1=names["gate_up_weight"],
        scales1=names["gate_up_scales"],
        weight2=names["down_weight"],
        scales2=names["down_scales"],
    )
    if weights_prepacked in (None, -1):
        assert "weights_prepacked" not in recorded
    else:
        assert recorded["weights_prepacked"] == weights_prepacked
    assert "nvfp4_weight_layout" not in recorded
    assert recorded["quant_type"] == "nvfp4" and recorded["block_size"] == 16


def test_ple_shards_preserve_fp8_scale_and_order(checkpoint):
    model = load(checkpoint)
    embedding = model.layers[1].ple.ple_embedding
    assert embedding.eos_token_id == 0
    assert embedding.ngram_embedding.weight.dtype == torch.float8_e4m3fn
    assert embedding.ngram_embedding.weight.shape == (8, 8)
    assert embedding.ngram_embedding.weight.float()[:, 0].tolist() == [1.0] * 4 + [2.0] * 4
    assert embedding.ngram_embedding.weight_scale.item() == 0.25


def test_mtp_block_fp8_is_preserved_without_transformers(checkpoint):
    model = load(checkpoint, num_layers=1)
    mtp = Qwen4ExpMTPModel.from_modelopt(model, None, True)
    assert mtp.embedding is model.embedding
    assert mtp.lm_head is model.lm_head
    experts = mtp.layers[0].mlp.experts
    assert experts.quant_type == "fp8_block"
    for expert_id in range(2):
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(getattr(experts, str(expert_id)), name)
            value = 1 + expert_id * 3 + ("gate_proj", "up_proj", "down_proj").index(name)
            assert projection.weight.dtype == torch.float8_e4m3fn
            assert torch.equal(
                projection.weight.view(torch.uint8),
                torch.full((16, 16), value).to(torch.float8_e4m3fn).view(torch.uint8),
            )
            assert projection.weight_scale_inv.dtype == torch.bfloat16
            assert projection.weight_scale_inv.item() == value + 1.0
    assert mtp.layers[0].self_attn.indexer.index_qk_proj.weight.shape == (16, 16)
    assert model.handles == {}


def test_visual_blocks_are_ordered_and_loaded_lazily(checkpoint):
    config_module = pytest.importorskip("transformers.models.qwen4_exp.configuration_qwen4_exp")
    modeling_module = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    from safetensors.torch import load_file  # noqa: PLC0415

    config = json.loads((checkpoint / "config.json").read_text())
    visual = modeling_module.Qwen4ExpVisionModel(config_module.Qwen4ExpVisionConfig(**config["vision_config"])).to(
        torch.bfloat16
    )
    tensors = load_file(checkpoint / "model.safetensors")
    tensors.update({f"model.visual.{name}": value.contiguous() for name, value in visual.state_dict().items()})
    save_file(tensors, checkpoint / "model.safetensors")
    model = load(checkpoint)
    assert not hasattr(model.model, "visual")
    visual = model.load_visual()
    assert visual.blocks[0].attn.qkv.weight.shape == (48, 16)
    assert visual.num_grid_per_side == 4
    assert visual.rotary_pos_emb.inv_freq.device.type == "cpu"
    assert visual.blocks[0].norm1.eps == 1e-6
    assert model.handles == {}


@pytest.mark.parametrize("ep", ["cuda", "webgpu"])
def test_native_mtp_expert_initializers_preserve_checkpoint_bytes(checkpoint, ep):
    mtp = load(checkpoint).load_mtp()
    model = object.__new__(Qwen4ExpMTPTextModel)
    model.ep = ep
    model.io_dtype = ir.DataType.FLOAT16
    model.moe_attrs = {"num_experts": 2}
    model.moe_intermediate_size = model.hidden_size = 16
    captured = {}
    model.make_initializer = lambda tensor, name, **kwargs: captured.setdefault(name, tensor)
    model.make_moe_preprocessing(0, mtp.layers[0].mlp, "hidden")
    names = model.make_moe_expert_names(0)
    assert model.moe_attrs["quant_type"] == "fp8"
    assert model.moe_attrs["activation_type"] == "silu"
    assert model.moe_attrs["swiglu_fusion"] == 0
    assert captured[names["gate_up_weight"]].dtype == ir.DataType.FLOAT8E4M3FN
    assert captured[names["gate_up_scales"]].shape == (2, 1, 1)
    assert captured[names["gate_up_scales"]].dtype == torch.bfloat16
    experts = mtp.layers[0].mlp.experts
    up_weight, up_scales = model.moe_attrs["up_projection_names"]
    for weight_name, projection in (
        (names["gate_up_weight"], "gate_proj"),
        (up_weight, "up_proj"),
        (names["down_weight"], "down_proj"),
    ):
        weight = captured[weight_name]
        expected = torch.stack([getattr(getattr(experts, str(i)), projection).weight for i in range(2)])
        assert weight.tobytes() == expected.view(torch.uint8).numpy().tobytes()
    expert = getattr(experts, "0")
    assert torch.equal(captured[up_scales][0], expert.up_proj.weight_scale_inv)
    assert names["gate_up_bias"] == names["down_bias"] == ""
    model.moe_attrs.update(
        top_k=1,
        normalize_routing_weights=True,
        use_sparse_mixer=False,
        activation_alpha=1.0,
        activation_beta=0.0,
        swiglu_limit=None,
    )
    recorded = {}
    model.make_node = lambda op_type, **kwargs: recorded.update(op_type=op_type, **kwargs)
    model.make_value = lambda *args, **kwargs: None
    model.make_hidden_state_shape = lambda: ["batch", "sequence", 16]
    model.make_moe_op(
        "/model/layers.0/moe/QMoE",
        root_input="hidden",
        router_probs="router",
        weight1=names["gate_up_weight"],
        scales1=names["gate_up_scales"],
        weight2=names["down_weight"],
        scales2=names["down_scales"],
    )
    assert recorded["quant_type"] == "fp8" and recorded["block_size"] == 128
    assert recorded["inputs"][8:10] == [up_weight, up_scales]
    assert recorded["inputs"][4] == recorded["inputs"][7] == ""


def test_incomplete_ple_shards_are_rejected(checkpoint):
    model = load(checkpoint, num_layers=1)
    model.text_config["split_ngram_parts"] = 3
    try:
        with pytest.raises(ValueError, match="Incomplete.*PLE"):
            model.make_ple("model.language_model.layers.1.ple")
    finally:
        model.close()


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("multimodal", [False, True])
def test_nvfp4_mtp_unquantized_module_config_and_explicit_override(monkeypatch, explicit, multimodal):
    config = QuantConfig.from_dict({"io_dtype": "fp16", "moe": {"type": "nvfp4"}})
    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.decoder = SimpleNamespace(quant_type="modelopt", quant_config=config)
    wrapper.mtp_attrs = {"multimodal_rotary": multimodal}
    runtime_options = {
        "use_paged_attention": True,
        "paged_block_size": 256,
        "enable_webgpu_graph": True,
        "gpu_utilization_factor": 0.25,
        "max_batch_size": 1,
        "state_update_capacity": 7,
        "max_draft_tokens": 7,
    }
    options = {"_quant_config": config, **runtime_options}
    if explicit:
        options["mtp_quant_config"] = QuantConfig.from_dict({"io_dtype": "bf16", "moe": {"type": "int8"}})
    captured = {}

    def mtp_builder(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options, multimodal_rotary=False):
        captured.update(io_dtype=io_dtype, options=extra_options, multimodal=multimodal_rotary)
        return SimpleNamespace(sparse_indexer_attrs={"index_share": {"enabled": True}})

    monkeypatch.setitem(Qwen4ExpModel.make_mtp_model.__globals__, "Qwen4ExpMTPTextModel", mtp_builder)
    wrapper.make_mtp_model(SimpleNamespace(), ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", None, options)
    assert captured["options"]["_quant_config"].moe.type == ("int8" if explicit else "none")
    assert captured["io_dtype"] == (ir.DataType.BFLOAT16 if explicit else ir.DataType.FLOAT16)
    assert all(captured["options"][key] == value for key, value in runtime_options.items())
    assert config.moe.type == "nvfp4"
    assert captured["multimodal"] is multimodal
    assert wrapper.mtp_attrs["index_share"]["enabled"]


def test_fp8_blocks_validate_partial_blocks_without_conversion():
    projection = SimpleNamespace(
        weight=torch.ones((129, 129), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    )
    original_weight = projection.weight
    original_scale = projection.weight_scale_inv
    object.__new__(Qwen4ModeloptModel).validate_fp8_blocks(projection)
    assert projection.weight is original_weight
    assert projection.weight_scale_inv is original_scale


def test_mtp_layernorm_op_uses_onnx_domain():
    model = object.__new__(Qwen4ExpMTPTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.hidden_size = 16
    model.use_paged_attention = False
    model.layernorm_attrs = {"add_offset": 1, "epsilon": 1e-6}
    recorded = []
    model.make_initializer = lambda *args, **kwargs: None
    model.make_value = lambda *args, **kwargs: None
    model.make_node = lambda *args, **kwargs: recorded.append(kwargs)
    model.make_layernorm_subgraph(
        "/model/mtp/norm",
        op_type="SimplifiedLayerNormalization",
        inputs=["hidden", "weight"],
        outputs=["normalized"],
        skip=False,
        new_io_dtype=model.io_dtype,
        epsilon=model.layernorm_attrs["epsilon"],
        axis=-1,
        stash_type=1,
    )
    assert recorded[0].get("domain", "") == ""


@pytest.mark.parametrize("scale", [None, torch.ones(1), torch.zeros((2, 2)), torch.full((2, 2), float("nan"))])
def test_fp8_blocks_reject_invalid_scales(scale):
    projection = SimpleNamespace(weight=torch.ones((129, 129), dtype=torch.float8_e4m3fn), weight_scale_inv=scale)
    with pytest.raises(ValueError, match="scale"):
        object.__new__(Qwen4ModeloptModel).validate_fp8_blocks(projection)
