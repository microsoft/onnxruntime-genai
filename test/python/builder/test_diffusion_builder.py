# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import pytest
from onnx.reference import ReferenceEvaluator

pytest.importorskip("onnxruntime.quantization.matmul_nbits_quantizer")

sys.path.insert(0, str(Path(__file__).parents[3] / "src/python/py"))

from models.builders.base import Model
from models.builders.sd15_safety import Sd15SafetyCheckerModel
from models.diffusion import Sd15UpdateModel, load_sd15_component
from models.flux2_klein import (
    KleinEulerModel,
    dev_checkpoint,
    dev_prompt_template_filename,
    export_manifest,
    package_flux2_klein,
    validate_export_manifest,
    validate_pinned_checkpoint,
    write_export_manifest,
)
from models.flux3_image_klein import validate_checkpoint as validate_flux3_checkpoint
from models.loaders.sd15_safety import Sd15SafetyHead

from models import diffusion, flux3_image_klein


@pytest.mark.parametrize(
    ("width", "override"),
    [
        (7680, "text_encoder/model.safetensors"),
        (12288, "text_encoder/model.safetensors"),
        (12288, "transformer/diffusion_pytorch_model.safetensors"),
    ],
)
def test_klein_checkpoint_rejects_unsharded_weight_override(tmp_path, width, override):
    for role in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        (tmp_path / role).mkdir()
    (tmp_path / "transformer/config.json").write_text(
        json.dumps({"in_channels": 128, "joint_attention_dim": width}), encoding="utf-8"
    )
    (tmp_path / override).touch()
    with pytest.raises(ValueError, match="Unexpected checkpoint entry") as error:
        validate_pinned_checkpoint(tmp_path)
    assert str(error.value).startswith(f"Unexpected checkpoint entry: {override}.")


@pytest.mark.parametrize(
    "override", ["text_encoder/model.safetensors", "transformer/diffusion_pytorch_model.fp8.safetensors"]
)
def test_flux3_checkpoint_rejects_weight_overrides_before_loading(tmp_path, override):
    for role in ("text_encoder", "transformer", "vae"):
        (tmp_path / role).mkdir()
    (tmp_path / override).touch()
    with pytest.raises(ValueError, match="Unexpected checkpoint entry") as error:
        validate_flux3_checkpoint(tmp_path)
    assert str(error.value).startswith(f"Unexpected checkpoint entry: {override}.")


@pytest.mark.parametrize(
    ("port", "defect", "error"),
    [
        (None, None, None),
        ("target_timestep", "missing", r"denoiser must have inputs .*target_timestep"),
        ("target_timestep", "dtype", r"'target_timestep' has unsupported dtype"),
        ("target_timestep", "rank", r"'target_timestep' has incompatible rank"),
        ("txt_ids", "dtype", r"'txt_ids' has unsupported dtype"),
        ("img_ids", "rank", r"'img_ids' has incompatible rank"),
    ],
)
def test_flux3_package_contract_and_owned_weights(tmp_path, monkeypatch, port, defect, error):
    source = tmp_path / "source"
    checkpoint = source / "checkpoint"
    (checkpoint / "text_encoder").mkdir(parents=True)
    for name in ("LICENSE.md", "NOTICE.md", "text_encoder/LICENSE"):
        (checkpoint / name).write_text("test fixture", encoding="utf-8")
    # Use small ONNX fixtures; the pinned checkpoint and tokenizer are qualified separately.
    monkeypatch.setattr(flux3_image_klein, "validate_checkpoint", Mock())
    tokenizer = Mock(pad_token_id=151643)
    tokenizer.apply_chat_template.return_value = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    tokenizer.save_pretrained.side_effect = lambda path: path.mkdir()
    monkeypatch.setattr(flux3_image_klein, "prompt_tokenizer", lambda _: tokenizer)

    ints, bf16, fp32 = ir.DataType.INT64, ir.DataType.BFLOAT16, ir.DataType.FLOAT
    latent = (bf16, [1, "image_tokens", 128])
    condition = (bf16, [1, "text_tokens", 20480])
    denoiser_inputs = {
        "hidden_states": latent,
        "timestep": (bf16, [1]),
        "target_timestep": (bf16, [1]),
        "encoder_hidden_states": condition,
        "txt_ids": (fp32, ["text_tokens", 4]),
        "img_ids": (fp32, ["image_tokens", 4]),
    }
    if defect == "missing":
        del denoiser_inputs[port]
    elif defect == "dtype":
        denoiser_inputs[port] = (ints, denoiser_inputs[port][1])
    elif defect == "rank":
        dtype, dims = denoiser_inputs[port]
        denoiser_inputs[port] = (dtype, [1, *dims])

    weights = {}
    components = (
        (
            "text_encoder",
            {name: (ints, [1, "text_tokens"]) for name in ("input_ids", "attention_mask")},
            "encoder_hidden_states",
            condition,
        ),
        ("denoiser", denoiser_inputs, "noise_prediction", latent),
        ("vae_decoder", {"latent_sample": (bf16, [1, "h", "w", 128])}, "decoded", (fp32, [1, 3, "height", "width"])),
    )
    for i, (role, inputs, output, (dtype, dims)) in enumerate(components, 1):
        model = Model(graph_name=role, graph_opset=23)
        for name, (input_dtype, shape) in inputs.items():
            model.graph.inputs.append(model.make_value(name, input_dtype, shape))
        array_dtype = ml_dtypes.bfloat16 if dtype == bf16 else np.float32
        weights[role] = np.full([dim if isinstance(dim, int) else 32 for dim in dims], i, dtype=array_dtype)
        model.make_initializer(weights[role], "weights")
        model.make_node("Identity", inputs=["weights"], outputs=[output], name="output")
        model.graph.outputs.append(model.make_value(output, dtype, dims))
        model.save_onnx_model(model.model, source / f"{role}.onnx")
    (source / "flux3_export.json").write_text(
        json.dumps(export_manifest(source, flux3_image_klein.checkpoint_revision())), encoding="utf-8"
    )

    destination = tmp_path / "package"
    if error:
        with pytest.raises(ValueError, match=error):
            flux3_image_klein.package_flux3_image_klein(source, destination, checkpoint)
        assert not destination.exists()
        return

    flux3_image_klein.package_flux3_image_klein(source, destination, checkpoint)
    shutil.rmtree(source)
    relocated = destination.rename(tmp_path / "relocated")
    for role, expected in weights.items():
        path = relocated / f"{role}.onnx"
        graph = onnx.load(path, load_external_data=False).graph
        locations = {
            entry.value for tensor in graph.initializer for entry in tensor.external_data if entry.key == "location"
        }
        assert locations == {f"{role}.onnx.data"}
        onnx.checker.check_model(path)
        reloaded = onnx.load(path).graph
        tensor = next(tensor for tensor in reloaded.initializer if tensor.name == "weights")
        actual = onnx.numpy_helper.to_array(tensor)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("license_content", [None, "modified license"])
def test_dev_package_requires_pinned_license(tmp_path, license_content):
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "transformer").mkdir(parents=True)
    (checkpoint / "transformer/config.json").write_text('{"joint_attention_dim": 15360}', encoding="utf-8")
    if license_content is not None:
        (checkpoint / "LICENSE.md").write_text(license_content, encoding="utf-8")
    source = tmp_path / "components"
    source.mkdir()
    destination = tmp_path / "package"
    with pytest.raises(ValueError, match=r"LICENSE\.md does not match the pinned FLUX\.2 dev checkpoint"):
        package_flux2_klein(source, destination, checkpoint)
    assert not destination.exists()


@pytest.mark.parametrize(
    "replacement",
    [
        "revision",
        "denoiser.onnx",
        "denoiser.onnx.data",
        "vae_encoder.onnx.data",
        "vae_encoder.onnx",
        dev_prompt_template_filename(),
    ],
)
def test_flux2_export_manifest_rejects_mixed_exports(tmp_path, replacement):
    def save(role, value):
        source = Model(graph_name=role, graph_opset=23)
        source.make_initializer(np.full(1024, value, dtype=np.float32), "weights")
        source.graph.outputs.append(source.values["weights"])
        source.save_onnx_model(source.model, tmp_path / f"{role}.onnx")

    for role in ("text_encoder", "denoiser", "vae_decoder"):
        save(role, 1)
    if replacement.startswith("vae_encoder."):
        save("vae_encoder", 2)
    revision = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    template = dev_prompt_template_filename()
    if replacement == template:
        revision = dev_checkpoint().revision
        (tmp_path / template).write_text("<s>[SYSTEM_PROMPT]Reference[/SYSTEM_PROMPT][INST]{prompt}[/INST]")
    write_export_manifest(tmp_path, revision)
    validate_export_manifest(tmp_path, revision)
    path = tmp_path / replacement
    if replacement == "vae_encoder.onnx":
        moved = tmp_path / "other" / path.name
        moved.parent.mkdir()
        path.rename(moved)
        try:
            path.symlink_to(moved)
        except (OSError, NotImplementedError) as error:
            pytest.skip(f"Cannot create a symbolic link: {error}")
        with pytest.raises(ValueError, match="must not be symbolic links"):
            validate_export_manifest(tmp_path, revision)
        return
    if replacement == "revision":
        revision = "1498bcb8aaebb230bae82c34b02ecc4087beebac"
    elif path.suffix == ".onnx":
        graph = onnx.load(path, load_external_data=False)
        graph.doc_string = "replacement graph"
        onnx.save(graph, path)
    elif replacement == template:
        path.write_text("<s>[SYSTEM_PROMPT]Different[/SYSTEM_PROMPT][INST]{prompt}[/INST]")
    else:
        path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="do not match the export manifest"):
        validate_export_manifest(tmp_path, revision)


def test_klein_euler_preserves_bf16_increment_rounding(tmp_path):
    step = KleinEulerModel()
    path = tmp_path / "scheduler_step.onnx"
    step.save_onnx_model(step.model, path, inline_small_initializers=True)
    sample = np.zeros((1, 1, 128), dtype=np.uint16)
    prediction = np.zeros_like(sample)
    # Pinned last-step values where an all-FP32 update produces different BF16 bits.
    sample.flat[:8] = [0x3D6C, 0xBEFE, 0x3F7D, 0xBEF4, 0x3F32, 0xBE0B, 0x3E28, 0x3F12]
    prediction.flat[:8] = [0x3F50, 0x3F27, 0x4042, 0xBF5D, 0x3F5D, 0xBF78, 0xBF26, 0x3F25]
    dtype = ml_dtypes.bfloat16
    (result,) = ReferenceEvaluator(str(path)).run(
        None,
        {
            "sample": sample.view(dtype),
            "prediction": prediction.view(dtype),
            "sigma_delta": np.array([0xBF34], dtype=np.uint16).view(dtype),
        },
    )
    expected = [0xBF03, 0xBF74, 0xBF92, 0x3E04, 0x3DB8, 0x3F0B, 0x3F1E, 0x3DF0]
    np.testing.assert_array_equal(result.view(np.uint16).flat[:8], expected)


@pytest.mark.parametrize("shape", [[2, 4, 64, 64], ["batch", "channels", "height", "width"]])
def test_sd15_component_rejects_incompatible_dimensions(tmp_path, shape):
    source = Model(graph_name="test_unet", graph_opset=18)
    fp32 = ir.DataType.FLOAT
    source.graph.inputs.append(source.make_value("sample", fp32, shape))
    source.make_node("Identity", inputs=["sample"], outputs=["out_sample"], name="test_prediction")
    source.make_value("out_sample", fp32, shape)
    source.graph.outputs.append(source.values["out_sample"])
    role = tmp_path / "unet"
    role.mkdir()
    source.save_onnx_model(source.model, role / "model.onnx", inline_small_initializers=True)

    dynamic_latent = ((fp32,), ((2, None), 4, None, None))
    with pytest.raises(ValueError, match="'sample' has incompatible shape"):
        load_sd15_component(tmp_path, "unet", {"sample": dynamic_latent}, ("out_sample", *dynamic_latent))


def test_sd15_component_rejects_sequence_output(tmp_path):
    h, t = onnx.helper, onnx.TensorProto
    shape = [2, 77, 768]
    graph = h.make_graph(
        [h.make_node("SequenceConstruct", ["features"], ["last_hidden_state"])],
        "non_tensor_output",
        [h.make_tensor_value_info("features", t.FLOAT, shape)],
        [h.make_tensor_sequence_value_info("last_hidden_state", t.FLOAT, shape)],
    )
    role = tmp_path / "text_encoder"
    role.mkdir()
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10), role / "model.onnx")

    signature = ((ir.DataType.FLOAT,), tuple(shape))
    with pytest.raises(ValueError, match="'last_hidden_state' must be a dense tensor"):
        load_sd15_component(tmp_path, "text_encoder", {"features": signature}, ("last_hidden_state", *signature))


def test_sd15_package_owns_external_weights_after_relocation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    checkpoint = source / "checkpoint"
    checkpoint.mkdir(parents=True)

    def write_json(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    fp32 = ir.DataType.FLOAT
    embedding = [2, 77, 768]
    latent = [2, 4, "height", "width"]

    def save_component(path, inputs, output, shape, weights):
        model = Model(graph_name=path.parent.name, graph_opset=18)
        for name, (dtype, dims) in inputs.items():
            model.graph.inputs.append(model.make_value(name, dtype, dims))
        model.make_initializer(weights, "weights")
        model.make_node("Identity", inputs=["weights"], outputs=[output], name="output")
        model.graph.outputs.append(model.make_value(output, fp32, shape))
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_onnx_model(model.model, path)

    write_json(source / "model_index.json", {"_class_name": "StableDiffusionPipeline"})
    write_json(
        source / "scheduler/scheduler_config.json",
        {
            "_class_name": "PNDMScheduler",
            "beta_end": 0.012,
            "beta_schedule": "scaled_linear",
            "beta_start": 0.00085,
            "num_train_timesteps": 1000,
            "set_alpha_to_one": False,
            "skip_prk_steps": True,
            "steps_offset": 1,
        },
    )
    write_json(source / "vae_decoder/config.json", {"latent_channels": 4})
    vocab = {f"unused{i}": i for i in range(49406)}
    vocab.update({"<|startoftext|>": 49406, "<|endoftext|>": 49407})
    write_json(source / "tokenizer/vocab.json", vocab)
    (source / "tokenizer/merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    write_json(source / "tokenizer/tokenizer_config.json", {"model_max_length": 77})

    weights = {
        "text_encoder": np.full(embedding, 1, dtype=np.float32),
        "unet": np.full((2, 4, 8, 8), 2, dtype=np.float32),
        "vae_decoder": np.full((1, 3, 8, 8), 3, dtype=np.float32),
        "safety_checker": np.full((1, 1024), 4, dtype=np.float32),
    }
    save_component(
        source / "text_encoder/model.onnx",
        {"input_ids": (ir.DataType.INT64, [2, 77])},
        "last_hidden_state",
        embedding,
        weights["text_encoder"],
    )
    save_component(
        source / "unet/model.onnx",
        {"sample": (fp32, latent), "timestep": (fp32, []), "encoder_hidden_states": (fp32, embedding)},
        "out_sample",
        latent,
        weights["unet"],
    )
    save_component(
        source / "vae_decoder/model.onnx",
        {"latent_sample": (fp32, [1, *latent[1:]])},
        "sample",
        [1, 3, "height", "width"],
        weights["vae_decoder"],
    )

    def export_checker(_, output, processor):
        save_component(
            output, {"pixel_values": (fp32, [1, 3, 224, 224])}, "pooler_output", [1, 1024], weights["safety_checker"]
        )
        write_json(processor, {})
        return Sd15SafetyHead(
            projection=np.zeros((1024, 768), dtype=np.float32),
            special_care=np.zeros((768, 1), dtype=np.float32),
            special_thresholds=np.zeros(1, dtype=np.float32),
            concepts=np.zeros((768, 1), dtype=np.float32),
            concept_thresholds=np.zeros(1, dtype=np.float32),
        )

    monkeypatch.setattr(diffusion, "export_sd15_safety_encoder", export_checker)
    destination = tmp_path / "package"
    diffusion.package_sd15(source, destination, checkpoint)
    shutil.rmtree(source)
    for role, expected in weights.items():
        path = destination / f"{role}.onnx"
        graph = onnx.load(path, load_external_data=False).graph
        locations = {
            entry.value for tensor in graph.initializer for entry in tensor.external_data if entry.key == "location"
        }
        assert locations == {f"{role}.onnx.data"}
        onnx.checker.check_model(path)
        reloaded = onnx.load(path).graph
        tensor = next(tensor for tensor in reloaded.initializer if tensor.name == "weights")
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(tensor), expected)
    onnx.checker.check_model(destination / "scheduler_step.onnx")


@pytest.mark.parametrize(
    ("unet_dtype", "vae_dtype", "prediction_dtype", "decoded_dtype"),
    [
        (ir.DataType.FLOAT, ir.DataType.FLOAT, np.float32, np.float32),
        (ir.DataType.FLOAT16, ir.DataType.FLOAT, np.float16, np.float32),
        (ir.DataType.FLOAT, ir.DataType.FLOAT16, np.float32, np.float16),
    ],
)
def test_sd15_update_bindings_and_plms(tmp_path, unet_dtype, vae_dtype, prediction_dtype, decoded_dtype):
    ort = pytest.importorskip("onnxruntime")
    model = Sd15UpdateModel(unet_dtype, vae_dtype)
    path = tmp_path / "scheduler_step.onnx"
    model.save_onnx_model(model.model, path, inline_small_initializers=True)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    sample = np.arange(24, dtype=np.float32).reshape(1, 4, 2, 3) / 4
    # 0.5 * sample + (guided prediction - 2 * h0 + 4 * h1 - h2) / 8.
    inputs = {
        "sample": sample,
        "predictions": np.concatenate((sample, sample + 1)).astype(prediction_dtype),
        "history_0": sample + 2,
        "history_1": sample + 3,
        "history_2": sample - 1,
        "parameters": np.array([0.5, 0.125, -0.25, 0.5, -0.125, 3], np.float32),
    }
    outputs = ["next_sample", "guided_prediction", "unet_input", "vae_input"]
    next_sample, guided, unet_input, vae_input = session.run(outputs, inputs)
    expected = 0.75 * sample + 1.5
    np.testing.assert_array_equal(next_sample, expected)
    np.testing.assert_array_equal(guided, sample + 3)
    np.testing.assert_array_equal(unet_input, np.concatenate((expected, expected)).astype(prediction_dtype))
    np.testing.assert_array_equal(vae_input, (expected * np.float32(1 / 0.18215)).astype(decoded_dtype))
    assert unet_input.dtype == prediction_dtype
    assert vae_input.dtype == decoded_dtype


@pytest.mark.parametrize(
    ("special_margin", "concept_margin", "flagged"),
    [(0.0004, 0.0004, False), (0.0, 0.0006, True), (0.0004, -0.005, False), (0.0006, -0.005, True)],
)
def test_sd15_checker_rounding_and_special_care(tmp_path, special_margin, concept_margin, flagged):
    ort = pytest.importorskip("onnxruntime")
    source = Model(graph_name="test_vision_encoder", graph_opset=18)
    source.graph.inputs.append(source.make_value("pixel_values", ir.DataType.FLOAT, [1, 3, 224, 224]))
    source.make_initializer(np.zeros((1, 1024), dtype=np.float32), "pooled")
    source.make_node("Identity", inputs=["pooled"], outputs=["pooler_output"], name="test_pooler")
    source.graph.outputs.append(source.make_value("pooler_output", ir.DataType.FLOAT, [1, 1024]))
    head = Sd15SafetyHead(
        projection=np.zeros((1024, 768), dtype=np.float32),
        special_care=np.zeros((768, 1), dtype=np.float32),
        special_thresholds=np.array([-special_margin], dtype=np.float32),
        concepts=np.zeros((768, 1), dtype=np.float32),
        concept_thresholds=np.array([-concept_margin], dtype=np.float32),
    )
    model = Sd15SafetyCheckerModel(source.model, head)
    path = tmp_path / "safety_checker.onnx"
    model.save_onnx_model(model.model, path, inline_small_initializers=True)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [value.name for value in session.get_outputs()] == ["has_nsfw_concepts"]
    (result,) = session.run(None, {"pixel_values": np.zeros((1, 3, 224, 224), dtype=np.float32)})
    np.testing.assert_array_equal(result, np.array([flagged], dtype=np.bool_))
