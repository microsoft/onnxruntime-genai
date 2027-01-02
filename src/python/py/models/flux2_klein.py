# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package FLUX.2 ONNX components for GenAI."""

import argparse
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import onnx_ir as ir
from transformers import AutoTokenizer

from .builders.base import Model
from .diffusion import load_diffusion_component
from .loaders.component import ComponentModelLoader


@dataclass(frozen=True)
class Flux2Checkpoint:
    architecture: str
    revision: str
    conditioning_width: int


def dev_checkpoint():
    return Flux2Checkpoint("flux2-dev", "e8af80c9dd820ab07ee4171d024f03e5c4b3024b", 15360)


def dev_prompt_template_filename():
    return "prompt_template.txt"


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


def validate_dev_checkpoint(checkpoint, verify_weights):
    license_path = checkpoint / "LICENSE.md"
    if not license_path.is_file() or sha256(license_path) != (
        "468d9f4332c0c895e9132c035982a40a12750092603a2e910913cb49aa887d3b"
    ):
        raise ValueError(f"{license_path.name} does not match the pinned FLUX.2 dev checkpoint.")
    assets = [checkpoint / "model_index.json"]
    for role in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        assets.extend((checkpoint / role).iterdir())
    metadata, weights = hashlib.sha256(), hashlib.sha256()
    for path in sorted(assets):
        if path.suffix == ".safetensors" and not verify_weights:
            continue
        digest = weights if path.suffix == ".safetensors" else metadata
        digest.update(f"{path.relative_to(checkpoint).as_posix()}\0{sha256(path)}\n".encode())
    if metadata.hexdigest() != "4593eacb73bb04ef3c7fceca529c4ee85f0f0999d6599f45235abb872dfd7f09" or (
        verify_weights and weights.hexdigest() != "6ed39d5c940291fb294646a6184712575517ad2a2f0b8141a5e59f7368f4770d"
    ):
        raise ValueError("Expected the pinned FLUX.2 dev checkpoint.")
    return dev_checkpoint()


def validate_checkpoint(checkpoint):
    index = json.loads((checkpoint / "model_index.json").read_text(encoding="utf-8"))
    if index.get("_class_name") != "Flux2KleinPipeline" or index.get("is_distilled") is not True:
        raise ValueError("Expected the distilled FLUX.2 Klein checkpoint.")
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
    transformer = json.loads((checkpoint / "transformer" / "config.json").read_text(encoding="utf-8"))
    width = transformer.get("joint_attention_dim")
    if width == 15360:
        return validate_dev_checkpoint(checkpoint, verify_weights)
    if transformer.get("in_channels") != 128 or width not in (7680, 12288):
        raise ValueError("Expected a pinned distilled FLUX.2 Klein 4B or 9B transformer.")
    expected = {
        "model_index.json": "51a76cb1cf3ed37423a1128c79c22faee8e6fbe7f5aaeb737f0a258930dbaac0",
        "scheduler/scheduler_config.json": "067afb012cef64553a763447d1efd93daeffcc0123ca7e25b09f8de20b90762e",
        "text_encoder/generation_config.json": "4347b1aeed2b2b78bc059920a0b7f5fec71482e1344952b76d7665d638d71f13",
        "tokenizer/added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
        "tokenizer/chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        "tokenizer/special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
        "tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer/tokenizer_config.json": "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0",
        "tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        "vae/config.json": "0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948",
        "vae/diffusion_pytorch_model.safetensors": "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04",
    }
    if width == 7680:
        variant = Flux2Checkpoint("flux2-klein-4b", "e7b7dc27f91deacad38e78976d1f2b499d76a294", width)
        expected.update(
            {
                "text_encoder/config.json": "214b4c29a0d975e9fddf9994a5673f22cb2c4c5750352f9227c2c3251ebeab40",
                "text_encoder/model.safetensors.index.json": "06b3d5319b6d76d1a4a2433419180016cfd54ed62d086a5e6567a809f8c82634",
                "text_encoder/model-00001-of-00002.safetensors": "8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea",
                "text_encoder/model-00002-of-00002.safetensors": "82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07",
                "transformer/config.json": "09733c74a3da6d17dd0a0472a091a8950c7c6935889c32c16cc800ede05029de",
                "transformer/diffusion_pytorch_model.safetensors": "9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e",
            }
        )
    else:
        variant = Flux2Checkpoint("flux2-klein-9b", "1498bcb8aaebb230bae82c34b02ecc4087beebac", width)
        expected.update(
            {
                "LICENSE.md": "468d9f4332c0c895e9132c035982a40a12750092603a2e910913cb49aa887d3b",
                "text_encoder/config.json": "57866e90a1d6328a7ed53eca732bce106f86c76ab99d7629e01f0a319fa57998",
                "text_encoder/model.safetensors.index.json": "e7e4bdc58d3302c97357f27979b270987dd620cf0cd9b1c130e3a51c9d64df95",
                "text_encoder/model-00001-of-00004.safetensors": "c0dc64934ae0f730ddc80d99af44968d01a89e8454df07d762096ea1356446bc",
                "text_encoder/model-00002-of-00004.safetensors": "d58533b468c31caa0222540a8aefddea1d74dc6e1fee928da8556d3d85729d6e",
                "text_encoder/model-00003-of-00004.safetensors": "74927fec432e050365bf757bb30348f560a44394efac89f492680b7c910b64fd",
                "text_encoder/model-00004-of-00004.safetensors": "cb73f466fade5716702bda38d4e3b321c9358c39889e46fb9d613fb038bfcb2f",
                "transformer/config.json": "e82d0d325aff03c3b3b33a1634c47a5f88867478f53071b9c9a39c99010c5d46",
                "transformer/diffusion_pytorch_model.safetensors.index.json": "96fe598b12bdfa266f54c2a6027dedc6e87016cce7e19cb2821a8b7deaf9deb9",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": "cb942a7072865a1d06e47a3361f9ba8746e68ad207c8499083bcb735869f5102",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": "ca568a31d19c03ddbcfd8b2d4ec7dbd16dcefbaa50b7aef1b8ceefd6e6eb0970",
            }
        )
    for role in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae"):
        for file in (checkpoint / role).iterdir():
            relative = f"{role}/{file.name}"
            if relative not in expected:
                raise ValueError(f"Unexpected checkpoint entry: {relative}. Use an unmodified pinned snapshot.")
    for path, digest in expected.items():
        if not verify_weights and path.endswith(".safetensors"):
            continue
        if sha256(checkpoint / path) != digest:
            raise ValueError(f"{path} does not match the pinned checkpoint for {variant.architecture}.")
    return variant


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_manifest(source, revision, *, optional_roles=()):
    files = {}
    roles = ("text_encoder", "denoiser", "vae_decoder")
    roles += tuple(
        role
        for role in optional_roles
        if any(path.exists() or path.is_symlink() for path in (source / f"{role}.onnx", source / f"{role}.onnx.data"))
    )
    for role in roles:
        graph = source / f"{role}.onnx"
        data = source / f"{graph.name}.data"
        if graph.is_symlink() or data.is_symlink():
            raise ValueError(f"{graph.name} and {data.name} must not be symbolic links.")
        loader = ComponentModelLoader(graph, role)
        tensors = loader.load().meta["builder_config.external_tensors"]
        if {str(tensor.location) for tensor in tensors} != {data.name}:
            raise ValueError(f"{graph.name} must use its own {data.name} file.")
        files.update({path.name: sha256(path) for path in (graph, data)})
    if revision == dev_checkpoint().revision:
        template = dev_prompt_template_filename()
        files[template] = sha256(source / template)
    return {"checkpoint_revision": revision, "sha256": files}


def write_export_manifest(source, revision):
    manifest = export_manifest(source, revision, optional_roles=("vae_encoder",))
    (source / "klein_export.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def validate_export_manifest(source, revision):
    path = source / "klein_export.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != export_manifest(
        source, revision, optional_roles=("vae_encoder",)
    ):
        raise ValueError(
            "FLUX.2 assets do not match the export manifest. Export them together from the pinned checkpoint."
        )


def package_flux2_klein(source: Path, destination: Path, checkpoint: Path):
    source = source.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    variant = validate_pinned_checkpoint(checkpoint, verify_weights=False)
    dev = variant.architecture == "flux2-dev"
    tokenizer = None if dev else validate_checkpoint(checkpoint)
    validate_export_manifest(source, variant.revision)
    if dev:
        template_path = source / dev_prompt_template_filename()
        template = template_path.read_text(encoding="utf-8")
        if template.count("{prompt}") != 1 or not template.startswith("<s>[SYSTEM_PROMPT]") or "\0" in template:
            raise ValueError("Invalid FLUX.2 dev prompt template.")
    bf16, ints, fp32 = (ir.DataType.BFLOAT16,), (ir.DataType.INT64,), (ir.DataType.FLOAT,)
    text = (ints, (1, 512))
    condition = (bf16, (1, 512, variant.conditioning_width))
    latent = (bf16, (1, None, 128))
    denoiser = {
        "hidden_states": latent,
        "timestep": (bf16, (1,)),
        "encoder_hidden_states": condition,
        "txt_ids": (ints, (1, 512, 4)),
        "img_ids": (ints, (1, None, 4)),
    }
    if dev:
        denoiser["guidance"] = (fp32, (1,))
    components = (
        ("text_encoder", {"input_ids": text, "attention_mask": text}, ("encoder_hidden_states", *condition)),
        ("denoiser", denoiser, ("noise_prediction", *latent)),
        ("vae_decoder", {"latent_sample": (bf16, (1, None, None, 128))}, ("decoded", fp32, (1, 3, None, None))),
    )
    if (source / "vae_encoder.onnx").is_file():
        if variant.architecture != "flux2-klein-4b":
            raise ValueError("Image editing packages require distilled FLUX.2 Klein 4B.")
        components += (("vae_encoder", {"pixels": (bf16, (1, 3, None, None))}, ("reference_latents", *latent)),)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "package"
        staged.mkdir()
        for role, inputs, output in components:
            load_diffusion_component(source / f"{role}.onnx", role, inputs, output).save_model(staged)
        step = KleinEulerModel()
        step.save_onnx_model(step.model, staged / "scheduler_step.onnx", inline_small_initializers=True)
        if dev:
            (staged / "tokenizer").mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                shutil.copyfile(checkpoint / "tokenizer" / name, staged / "tokenizer" / name)
            shutil.copyfile(template_path, staged / template_path.name)
            shutil.copyfile(checkpoint / "LICENSE.md", staged / "LICENSE.md")
        else:
            tokenizer.save_pretrained(staged / "tokenizer")
            for license_file in checkpoint.glob("LICENSE*"):
                if license_file.is_file():
                    shutil.copyfile(license_file, staged / license_file.name)
        (staged / "genai_config.json").write_text(
            json.dumps({"diffusion": {"version": 1, "architecture": variant.architecture}}, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}")
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local directory with FLUX.2 ONNX components.")
    parser.add_argument("--output", type=Path, required=True, help="New GenAI diffusion package directory.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original local FLUX.2 checkpoint.")
    args = parser.parse_args()
    package_flux2_klein(args.input, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
