# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package ONNX diffusion components for ONNX Runtime GenAI."""

import argparse
import json
import shutil
import tempfile
from html import unescape
from html.entities import html5
from pathlib import Path

import numpy as np
import onnx_ir as ir
from transformers import CLIPTokenizerFast

from .builders.base import Model
from .builders.onnx_source import OnnxSourceModel
from .builders.sd15_safety import Sd15SafetyCheckerModel
from .loaders.sd15_safety import export_sd15_safety_encoder


def _clip_html_entities():
    entities = {name[:-1]: value for name, value in html5.items() if name.endswith(";")}
    # Match CLIP's limited uppercase aliases without overriding HTML5 names.
    aliases = {
        name.upper(): value.upper()
        for name, value in entities.items()
        if name.islower() and unescape(f"&{name.upper()};") == f"&{name.upper()};"
    }
    return entities | aliases


class Sd15UpdateModel(Model):
    """Keep PLMS history, classifier-free guidance and the next UNet input on-device."""

    def __init__(self, unet_dtype, vae_dtype):
        super().__init__(graph_name="sd15_update", graph_opset=18)
        fp32 = ir.DataType.FLOAT
        latent = [1, 4, "height", "width"]
        batch = [2, *latent[1:]]
        for name, dtype, shape in (
            ("sample", fp32, latent),
            ("predictions", unet_dtype, batch),
            ("history_0", fp32, latent),
            ("history_1", fp32, latent),
            ("history_2", fp32, latent),
            ("parameters", fp32, [6]),
        ):
            self.graph.inputs.append(self.make_value(name, dtype, shape))
        scales = ["sample_scale", *(f"prediction_scale_{i}" for i in range(4)), "guidance_scale"]
        self.make_split("split_scales", ["parameters"], scales, [fp32] * 6, [[1]] * 6, axis=0, num_outputs=6)

        predictions = "predictions"
        if unet_dtype != fp32:
            self.make_cast("cast_predictions", predictions, fp32, batch)
            predictions = "cast_predictions/output_0"
        self.make_split(
            "split_predictions",
            [predictions],
            ["negative", "positive"],
            [fp32, fp32],
            [latent, latent],
            axis=0,
            num_outputs=2,
        )
        self.make_sub("direction", ["positive", "negative"], fp32, latent)
        self.make_mul("guidance", ["direction/output_0", "guidance_scale"], fp32, latent)
        self.make_add("guided_prediction", ["negative", "guidance/output_0"], fp32, latent)

        self.make_mul("scaled_sample", ["sample", "sample_scale"], fp32, latent)
        combined = "scaled_sample/output_0"
        for i, prediction in enumerate(("guided_prediction/output_0", "history_0", "history_1", "history_2")):
            self.make_mul(f"scaled_prediction_{i}", [prediction, f"prediction_scale_{i}"], fp32, latent)
            self.make_add(f"combine_{i}", [combined, f"scaled_prediction_{i}/output_0"], fp32, latent)
            combined = f"combine_{i}/output_0"
        self.make_concat("next_unet_input", [combined, combined], fp32, batch)
        self.make_initializer(np.array(1.0 / 0.18215, dtype=np.float32), "vae_scale")
        self.make_mul("scaled_vae_input", [combined, "vae_scale"], fp32, latent)

        self.make_cast("unet_input", "next_unet_input/output_0", unet_dtype, batch)
        self.make_cast("vae_input", "scaled_vae_input/output_0", vae_dtype, latent)
        for value, name in (
            (combined, "next_sample"),
            ("guided_prediction/output_0", "guided_prediction"),
            ("unet_input/output_0", "unet_input"),
            ("vae_input/output_0", "vae_input"),
        ):
            self.rename_value(value, name)
            self.graph.outputs.append(self.values[name])


def load_sd15_component(source, role, inputs, output):
    return load_diffusion_component(source / role / "model.onnx", role, inputs, output)


def load_diffusion_component(path, role, inputs, output):
    builder = OnnxSourceModel.from_pretrained(path, extra_options={"filename": f"{role}.onnx"})
    if {value.name for value in builder.graph.inputs} != set(inputs):
        raise ValueError(f"{role} must have inputs {', '.join(inputs)}.")
    outputs = {value.name: value for value in builder.graph.outputs}
    if output[0] not in outputs:
        raise ValueError(f"{role} is missing the {output[0]!r} output.")
    for value in builder.graph.inputs:
        validate_tensor(role, value, *inputs[value.name])
    validate_tensor(role, outputs[output[0]], *output[1:])
    return builder


def validate_tensor(role, value, dtypes, dimensions):
    if not isinstance(value.type, ir.TensorType):
        raise ValueError(f"{role} port {value.name!r} must be a dense tensor.")
    if value.dtype not in dtypes:
        raise ValueError(f"{role} tensor {value.name!r} has unsupported dtype {value.dtype}.")
    if value.shape is None or len(value.shape) != len(dimensions):
        raise ValueError(f"{role} tensor {value.name!r} has incompatible rank.")
    for actual, expected in zip(value.shape, dimensions, strict=True):
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if (actual if isinstance(actual, int) else None) not in allowed:
            raise ValueError(f"{role} tensor {value.name!r} has incompatible shape {value.shape}.")


def tensor_dtype(component, name):
    for value in component.graph.inputs:
        if value.name == name and value.dtype in {ir.DataType.FLOAT, ir.DataType.FLOAT16}:
            return value.dtype
    raise ValueError(f"{name} must be a float32 or float16 input.")


def validate_sd15_source(source):
    model_index = json.loads((source / "model_index.json").read_text(encoding="utf-8"))
    if model_index.get("_class_name") not in {"StableDiffusionPipeline", "ORTStableDiffusionPipeline"}:
        raise ValueError("Expected an exported StableDiffusionPipeline.")
    scheduler_path = source / "scheduler" / "scheduler_config.json"
    scheduler = json.loads(scheduler_path.read_text(encoding="utf-8"))
    expected_scheduler = {
        "_class_name": "PNDMScheduler",
        "beta_end": 0.012,
        "beta_schedule": "scaled_linear",
        "beta_start": 0.00085,
        "num_train_timesteps": 1000,
        "prediction_type": "epsilon",
        "set_alpha_to_one": False,
        "skip_prk_steps": True,
        "steps_offset": 1,
        "timestep_spacing": "leading",
        "trained_betas": None,
    }
    scheduler = {"prediction_type": "epsilon", "timestep_spacing": "leading", "trained_betas": None, **scheduler}
    if any(scheduler.get(key) != value for key, value in expected_scheduler.items()):
        raise ValueError("The export does not use the supported Stable Diffusion 1.5 PNDM preset.")
    vae = json.loads((source / "vae_decoder" / "config.json").read_text(encoding="utf-8"))
    if vae.get("latent_channels") != 4 or vae.get("scaling_factor", 0.18215) != 0.18215:
        raise ValueError("The export does not use Stable Diffusion 1.5 VAE latent scaling.")


def package_sd15(source: Path, destination: Path, checkpoint: Path) -> None:
    """Package one exported Stable Diffusion 1.5 snapshot in a new directory."""
    source = source.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    validate_sd15_source(source)
    tokenizer_path = source / "tokenizer"
    tokenizer = CLIPTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    if (tokenizer.model_max_length, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (
        77,
        49406,
        49407,
        49407,
    ):
        raise ValueError("Stable Diffusion 1.5 requires the CLIP 77-token context and its original special token IDs.")
    floats = (ir.DataType.FLOAT, ir.DataType.FLOAT16)
    int64 = (ir.DataType.INT64,)
    # Optimum can leave batch and sequence symbolic; channels must be fixed.
    embedding = (floats, ((2, None), (77, None), 768))
    latent_batch = (floats, ((2, None), 4, None, None))
    components = (
        ("text_encoder", {"input_ids": (int64, ((2, None), (77, None)))}, ("last_hidden_state", *embedding)),
        (
            "unet",
            {"sample": latent_batch, "timestep": ((*floats, *int64), ()), "encoder_hidden_states": embedding},
            ("out_sample", *latent_batch),
        ),
        (
            "vae_decoder",
            {"latent_sample": (floats, ((1, None), 4, None, None))},
            ("sample", floats, ((1, None), 3, None, None)),
        ),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "package"
        staged.mkdir()
        types = {}
        conditioning = None
        for role, inputs, output in components:
            component = load_sd15_component(source, role, inputs, output)
            if role == "text_encoder":
                conditioning = next(v.dtype for v in component.graph.outputs if v.name == output[0])
            elif role == "unet":
                types["unet_dtype"] = tensor_dtype(component, "sample")
                prediction = next(v.dtype for v in component.graph.outputs if v.name == output[0])
                if (
                    conditioning != tensor_dtype(component, "encoder_hidden_states")
                    or prediction != types["unet_dtype"]
                ):
                    raise ValueError("Text encoder and UNet have incompatible denoising tensor types.")
            elif role == "vae_decoder":
                types["vae_dtype"] = tensor_dtype(component, "latent_sample")
            component.save_model(staged)
        step = Sd15UpdateModel(**types)
        step.save_onnx_model(step.model, staged / "scheduler_step.onnx", inline_small_initializers=True)
        vision_path = Path(temp) / "checker_encoder.onnx"
        head = export_sd15_safety_encoder(checkpoint, vision_path, staged / "safety_checker_processor.json")
        Sd15SafetyCheckerModel(OnnxSourceModel.load_source(vision_path), head).save_model(staged)
        tokenizer.save_pretrained(staged / "tokenizer")
        (staged / "tokenizer" / "html_entities.json").write_text(
            json.dumps(_clip_html_entities(), ensure_ascii=False),
            encoding="utf-8",
        )
        for license_file in checkpoint.glob("LICENSE*"):
            if license_file.is_file():
                shutil.copyfile(license_file, staged / license_file.name)
        (staged / "genai_config.json").write_text(
            json.dumps({"diffusion": {"version": 1, "architecture": "stable-diffusion-v1-5"}}, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local Stable Diffusion 1.5 ONNX export directory.")
    parser.add_argument("--output", type=Path, required=True, help="New GenAI diffusion package directory.")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Original local SD 1.5 checkpoint for the checker."
    )
    args = parser.parse_args()
    package_sd15(args.input, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
