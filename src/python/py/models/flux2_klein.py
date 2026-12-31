# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package distilled FLUX.2 Klein 4B ONNX components for GenAI."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import onnx_ir as ir
from transformers import AutoTokenizer

from .builders.base import Model
from .diffusion import load_diffusion_component


class KleinEulerModel(Model):
    """Keep FlowMatch Euler updates and their BF16 rounding on the CUDA device."""

    def __init__(self):
        super().__init__(graph_name="flux2_klein_euler", graph_opset=22)
        bf16, fp32 = ir.DataType.BFLOAT16, ir.DataType.FLOAT
        latent = [1, "tokens", 128]
        for name, shape in (("sample", latent), ("prediction", latent), ("sigma_delta", [1])):
            self.graph.inputs.append(self.make_value(name, bf16, shape))
        self.make_mul("increment", ["sigma_delta", "prediction"], bf16, latent)
        self.make_cast("increment_fp32", "increment/output_0", fp32, latent)
        self.make_cast("sample_fp32", "sample", fp32, latent)
        self.make_add("next_fp32", ["sample_fp32/output_0", "increment_fp32/output_0"], fp32, latent)
        self.make_cast("next_sample", "next_fp32/output_0", bf16, latent)
        self.rename_value("next_sample/output_0", "next_sample")
        self.graph.outputs.append(self.values["next_sample"])


def validate_checkpoint(checkpoint):
    index = json.loads((checkpoint / "model_index.json").read_text(encoding="utf-8"))
    if index.get("_class_name") != "Flux2KleinPipeline" or index.get("is_distilled") is not True:
        raise ValueError("Expected the distilled FLUX.2 Klein checkpoint.")
    transformer = json.loads((checkpoint / "transformer" / "config.json").read_text(encoding="utf-8"))
    if transformer.get("in_channels") != 128 or transformer.get("joint_attention_dim") != 7680:
        raise ValueError("Expected the FLUX.2 Klein 4B transformer.")
    scheduler = json.loads((checkpoint / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    required = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "use_dynamic_shifting": True,
        "time_shift_type": "exponential",
        "invert_sigmas": False,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "use_beta_sigmas": False,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }
    if any(scheduler.get(key) != value for key, value in required.items()):
        raise ValueError("Expected the distilled FLUX.2 Klein FlowMatch Euler preset.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True)
    if tokenizer.pad_token_id != 151643 or tokenizer.encode("<|im_start|>user\n", add_special_tokens=False) != [
        151644,
        872,
        198,
    ]:
        raise ValueError("Expected the FLUX.2 Klein Qwen tokenizer.")
    sample = "A stone bridge"
    expected = f"<|im_start|>user\n{sample}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    actual = tokenizer.apply_chat_template(
        [{"role": "user", "content": sample}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if actual != expected:
        raise ValueError("Expected the FLUX.2 Klein Qwen chat template.")
    return tokenizer


def package_flux2_klein(source: Path, destination: Path, checkpoint: Path):
    source = source.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    tokenizer = validate_checkpoint(checkpoint)
    bf16, ints, fp32 = (ir.DataType.BFLOAT16,), (ir.DataType.INT64,), (ir.DataType.FLOAT,)
    text = (ints, (1, 512))
    condition = (bf16, (1, 512, 7680))
    latent = (bf16, (1, None, 128))
    components = (
        ("text_encoder", {"input_ids": text, "attention_mask": text}, ("encoder_hidden_states", *condition)),
        (
            "denoiser",
            {
                "hidden_states": latent,
                "timestep": (bf16, (1,)),
                "encoder_hidden_states": condition,
                "txt_ids": (ints, (1, 512, 4)),
                "img_ids": (ints, (1, None, 4)),
            },
            ("noise_prediction", *latent),
        ),
        ("vae_decoder", {"latent_sample": (bf16, (1, None, None, 128))}, ("decoded", fp32, (1, 3, None, None))),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "package"
        staged.mkdir()
        for role, inputs, output in components:
            load_diffusion_component(source / f"{role}.onnx", role, inputs, output).save_model(staged)
        step = KleinEulerModel()
        step.save_onnx_model(step.model, staged / "scheduler_step.onnx", inline_small_initializers=True)
        tokenizer.save_pretrained(staged / "tokenizer")
        for license_file in checkpoint.glob("LICENSE*"):
            if license_file.is_file():
                shutil.copyfile(license_file, staged / license_file.name)
        (staged / "genai_config.json").write_text(
            json.dumps({"diffusion": {"version": 1, "architecture": "flux2-klein-4b"}}, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local directory with Klein ONNX components.")
    parser.add_argument("--output", type=Path, required=True, help="New GenAI diffusion package directory.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original local FLUX.2 Klein checkpoint.")
    args = parser.parse_args()
    package_flux2_klein(args.input, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
