# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).parents[3] / "src/python/py"))

from models.builders.base import Model
from models.builders.sd15_safety import Sd15SafetyCheckerModel
from models.diffusion import Sd15UpdateModel, load_sd15_component
from models.flux2_klein import (
    KleinEulerModel,
    dev_checkpoint,
    dev_prompt_template_filename,
    package_flux2_klein,
    validate_export_manifest,
    validate_pinned_checkpoint,
    write_export_manifest,
)
from models.loaders.sd15_safety import Sd15SafetyHead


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


@pytest.mark.parametrize("replacement", ["revision", "denoiser.onnx", "denoiser.onnx.data", dev_prompt_template_filename()])
def test_flux2_export_manifest_rejects_mixed_exports(tmp_path, replacement):
    def save(role, value):
        source = Model(graph_name=role, graph_opset=23)
        source.make_initializer(np.full(1024, value, dtype=np.float32), "weights")
        source.graph.outputs.append(source.values["weights"])
        source.save_onnx_model(source.model, tmp_path / f"{role}.onnx")

    for role in ("text_encoder", "denoiser", "vae_decoder"):
        save(role, 1)
    revision = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    template = dev_prompt_template_filename()
    if replacement == template:
        revision = dev_checkpoint().revision
        (tmp_path / template).write_text("<s>[SYSTEM_PROMPT]Reference[/SYSTEM_PROMPT][INST]{prompt}[/INST]")
    write_export_manifest(tmp_path, revision)
    validate_export_manifest(tmp_path, revision)
    path = tmp_path / replacement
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


@pytest.mark.parametrize(
    ("unet_dtype", "vae_dtype", "prediction_dtype", "decoded_dtype"),
    [
        (ir.DataType.FLOAT, ir.DataType.FLOAT, np.float32, np.float32),
        (ir.DataType.FLOAT16, ir.DataType.FLOAT, np.float16, np.float32),
        (ir.DataType.FLOAT, ir.DataType.FLOAT16, np.float32, np.float16),
    ],
)
def test_sd15_update_bindings_and_plms(tmp_path, unet_dtype, vae_dtype, prediction_dtype, decoded_dtype):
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
