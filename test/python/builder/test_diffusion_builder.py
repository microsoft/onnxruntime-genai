# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest

pytest.importorskip("onnxruntime.quantization.matmul_nbits_quantizer")

sys.path.insert(0, str(Path(__file__).parents[3] / "src/python/py"))

from models.builders.base import Model
from models.builders.sd15_safety import Sd15SafetyCheckerModel
from models.diffusion import Sd15UpdateModel, load_sd15_component
from models.loaders.sd15_safety import Sd15SafetyHead

from models import diffusion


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
