# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package distilled FLUX.3 Image Klein ONNX components for GenAI."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import onnx_ir as ir
from transformers import AutoTokenizer

from .diffusion import load_diffusion_component
from .flux2_klein import KleinEulerModel, export_manifest, sha256


def checkpoint_revision():
    return "3b767ff9b5261d71645e2ec49d87d298d955238d"


def validate_checkpoint(checkpoint, *, verify_weights=True):
    expected = {
        "LICENSE.md": "100a3a5af8f1a2943dca0d127671bcaa93ad894a63330825219f1a0a44451f22",
        "NOTICE.md": "a12f7eb0cab87ed210ffb0921425589a1c88abded6ba0c4285b4d32cbaf5f35c",
        "text_encoder/LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "text_encoder/chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
        "text_encoder/config.json": "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d",
        "text_encoder/generation_config.json": "8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44",
        "text_encoder/merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "text_encoder/model.safetensors.index.json": "58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b",
        "text_encoder/model-00001-of-00002.safetensors": "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
        "text_encoder/model-00002-of-00002.safetensors": "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
        "text_encoder/tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
        "text_encoder/tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
        "text_encoder/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        "transformer/config.json": "e748b382508f3171d1f4039688b23d1f809aebe4507b3ed5a29bca01b4b58877",
        "transformer/diffusion_pytorch_model.safetensors.index.json": (
            "cc3ba9b73dc3f10ff877dea398c1d48455a4b2164da5cbb7d92b4bb4b66040cc"
        ),
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": (
            "4f01de41470090586d7a25aa4aec93987724eae45db45b68de2b3f566f438a8b"
        ),
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": (
            "6f6217ab2c7ce5ef177ec202f79d4c2ddab78111c4645030c8828ec615d5f02c"
        ),
        "vae/config.json": "66564b3cd3f3f3ce5ce3cd4df72f1de883b242c7f338e27d420fe5ddcb0a6ed9",
        "vae/diffusion_pytorch_model.safetensors": "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5",
    }
    unused = {
        "text_encoder/" + name for name in ("README.md", "preprocessor_config.json", "video_preprocessor_config.json")
    }
    for role in ("text_encoder", "transformer", "vae"):
        for path in (checkpoint / role).iterdir():
            name = f"{role}/{path.name}"
            if name not in expected and name not in unused:
                raise ValueError(f"Unexpected checkpoint entry: {name}. Use the unmodified distilled snapshot.")
    for name, digest in expected.items():
        if not verify_weights and name.endswith(".safetensors"):
            continue
        if sha256(checkpoint / name) != digest:
            raise ValueError(f"{name} does not match the pinned distilled FLUX.3 Image Klein checkpoint.")


def prompt_tokenizer(checkpoint):
    directory = checkpoint / "text_encoder"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.chat_template = json.loads((directory / "chat_template.json").read_text(encoding="utf-8"))[
        "chat_template"
    ]
    return tokenizer


def format_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def component_contracts():
    bf16, ints, fp32 = (ir.DataType.BFLOAT16,), (ir.DataType.INT64,), (ir.DataType.FLOAT,)
    text = (ints, (1, None))
    condition = (bf16, (1, None, 20480))
    latent = (bf16, (1, None, 128))
    return (
        ("text_encoder", {"input_ids": text, "attention_mask": text}, ("encoder_hidden_states", *condition)),
        (
            "denoiser",
            {
                "hidden_states": latent,
                "timestep": (bf16, (1,)),
                "target_timestep": (bf16, (1,)),
                "encoder_hidden_states": condition,
                "txt_ids": (fp32, (None, 4)),
                "img_ids": (fp32, (None, 4)),
            },
            ("noise_prediction", *latent),
        ),
        ("vae_decoder", {"latent_sample": (bf16, (1, None, None, 128))}, ("decoded", fp32, (1, 3, None, None))),
    )


def package_flux3_image_klein(source: Path, destination: Path, checkpoint: Path):
    source = source.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    validate_checkpoint(checkpoint, verify_weights=False)
    manifest = json.loads((source / "flux3_export.json").read_text(encoding="utf-8"))
    if manifest != export_manifest(source, checkpoint_revision()):
        raise ValueError("FLUX.3 components do not match the export manifest.")
    tokenizer = prompt_tokenizer(checkpoint)
    if (
        tokenizer.pad_token_id != 151643
        or format_prompt(tokenizer, "{prompt}") != "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ):
        raise ValueError("Unexpected FLUX.3 Image Klein text prompt format.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "package"
        staged.mkdir()
        for role, inputs, output in component_contracts():
            load_diffusion_component(source / f"{role}.onnx", role, inputs, output).save_model(staged)
        step = KleinEulerModel()
        step.save_onnx_model(step.model, staged / "scheduler_step.onnx", inline_small_initializers=True)
        tokenizer.save_pretrained(staged / "tokenizer")
        for name in ("LICENSE.md", "NOTICE.md", "text_encoder/LICENSE"):
            target = staged / ("tokenizer/LICENSE" if name == "text_encoder/LICENSE" else name)
            shutil.copyfile(checkpoint / name, target)
        (staged / "genai_config.json").write_text(
            json.dumps({"diffusion": {"version": 1, "architecture": "flux3-image-klein"}}, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    package_flux3_image_klein(args.input, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
