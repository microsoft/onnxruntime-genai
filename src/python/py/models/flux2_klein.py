# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package distilled FLUX.2 Klein 4B ONNX components for GenAI."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import onnx_ir as ir
from transformers import AutoTokenizer

from .builders.base import Model
from .diffusion import load_diffusion_component
from .loaders.component import ComponentModelLoader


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


def validate_pinned_checkpoint(checkpoint, *, verify_weights=True):
    expected = {
        "model_index.json": "51a76cb1cf3ed37423a1128c79c22faee8e6fbe7f5aaeb737f0a258930dbaac0",
        "scheduler/scheduler_config.json": "067afb012cef64553a763447d1efd93daeffcc0123ca7e25b09f8de20b90762e",
        "text_encoder/config.json": "214b4c29a0d975e9fddf9994a5673f22cb2c4c5750352f9227c2c3251ebeab40",
        "text_encoder/generation_config.json": "4347b1aeed2b2b78bc059920a0b7f5fec71482e1344952b76d7665d638d71f13",
        "text_encoder/model.safetensors.index.json": "06b3d5319b6d76d1a4a2433419180016cfd54ed62d086a5e6567a809f8c82634",
        "text_encoder/model-00001-of-00002.safetensors": "8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea",
        "text_encoder/model-00002-of-00002.safetensors": "82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07",
        "tokenizer/added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
        "tokenizer/chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        "tokenizer/special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
        "tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer/tokenizer_config.json": "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0",
        "tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        "transformer/config.json": "09733c74a3da6d17dd0a0472a091a8950c7c6935889c32c16cc800ede05029de",
        "transformer/diffusion_pytorch_model.safetensors": "9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e",
        "vae/config.json": "0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948",
        "vae/diffusion_pytorch_model.safetensors": "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04",
    }
    for role in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        for file in (checkpoint / role).iterdir():
            relative = f"{role}/{file.name}"
            if relative not in expected:
                raise ValueError(f"Unexpected checkpoint entry: {relative}. Use an unmodified pinned snapshot.")
    for path, digest in expected.items():
        if not verify_weights and path.endswith(".safetensors"):
            continue
        if sha256(checkpoint / path) != digest:
            raise ValueError(f"{path} does not match the pinned distilled FLUX.2 Klein 4B checkpoint.")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_manifest(source):
    files = {}
    for role in ("text_encoder", "denoiser", "vae_decoder"):
        graph = source / f"{role}.onnx"
        data = f"{graph.name}.data"
        loader = ComponentModelLoader(graph, role)
        tensors = loader.load().meta["builder_config.external_tensors"]
        if {str(tensor.location) for tensor in tensors} != {data}:
            raise ValueError(f"{graph.name} must use its own {data} file.")
        files.update({name: sha256(source / name) for name in (graph.name, data)})
    return {"checkpoint_revision": "e7b7dc27f91deacad38e78976d1f2b499d76a294", "sha256": files}


def write_export_manifest(source):
    (source / "klein_export.json").write_text(json.dumps(export_manifest(source), indent=2) + "\n", encoding="utf-8")


def validate_export_manifest(source):
    path = source / "klein_export.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != export_manifest(source):
        raise ValueError(
            "Klein ONNX components do not match the export manifest. Export them together from the pinned checkpoint."
        )


def package_flux2_klein(source: Path, destination: Path, checkpoint: Path):
    source = source.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    validate_pinned_checkpoint(checkpoint, verify_weights=False)
    tokenizer = validate_checkpoint(checkpoint)
    validate_export_manifest(source)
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
