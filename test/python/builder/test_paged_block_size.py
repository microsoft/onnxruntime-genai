# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""Validation tests for the ``paged_block_size`` builder option.

The builder used to demand a multiple of 256. The ONNX Runtime PagedAttention op only
requires a power of two of at least 16 (``CheckInputs`` in ``paged_attention_helper.h``);
the multiple-of-256 rule belongs to one FlashAttention tile size, and a block below that
tile makes ORT fall back to another backend rather than reject the model. Which tile
applies depends on the head size of each model in the export, so the builder leaves the
choice to the caller and enforces only the op-level rule.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

MODELS_DIR = Path(__file__).parents[3] / "src" / "python" / "py" / "models"
sys.path.insert(0, str(MODELS_DIR))


def _load_builder_entrypoint_module():
    spec = importlib.util.spec_from_file_location("models_builder_entrypoint", MODELS_DIR / "builder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder_module = _load_builder_entrypoint_module()


def _check_extra_options(extra_options):
    builder_module.get_hf_details = lambda *args, **kwargs: {
        "hf_config": types.SimpleNamespace(tie_word_embeddings=True)
    }
    builder_module.check_extra_options("dummy-model", "", "", "fp16", "cuda", "", extra_options)


@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 256, 512, 1024, 2048])
def test_powers_of_two_are_accepted(block_size):
    options = {"use_paged_attention": "true", "paged_block_size": block_size}
    _check_extra_options(options)

    assert options["paged_block_size"] == block_size


def test_block_size_is_parsed_from_a_string():
    # Olive and the command line both hand extra options through as strings.
    options = {"use_paged_attention": "true", "paged_block_size": "64"}
    _check_extra_options(options)

    assert options["paged_block_size"] == 64


@pytest.mark.parametrize(
    ("model_type", "has_vision", "text_only", "provider", "supported"),
    [
        ("bailing_moe_v3_vl", True, False, "cuda", True),
        ("bailing_moe_v3_vl", True, True, "cuda", False),
        ("bailing_moe_v3_vl", False, False, "cuda", False),
        ("bailing_hybrid", True, False, "cuda", False),
        ("qwen3_5", True, False, "cuda", True),
        ("qwen3_5_moe", True, False, "cuda", True),
        ("qwen4_exp", True, False, "cuda", True),
        ("qwen4_exp", True, True, "cuda", False),
        ("qwen4_exp", False, False, "cuda", False),
        ("qwen4_exp_text", True, False, "cuda", False),
        ("qwen3_5", True, True, "cuda", True),
        ("qwen3_5_moe", False, True, "cuda", True),
        ("qwen3_5", True, True, "cpu", False),
        ("qwen3_5", False, False, "cuda", False),
        ("llama", True, False, "cuda", False),
    ],
)
def test_paged_excluded_embeddings_require_a_supported_export(
    monkeypatch, model_type, has_vision, text_only, provider, supported
):
    config = types.SimpleNamespace(
        model_type=model_type,
        vision_config=object() if has_vision else None,
        tie_word_embeddings=False,
    )
    monkeypatch.setattr(builder_module, "get_hf_details", lambda *args, **kwargs: {"hf_config": config})
    options = {"use_paged_attention": "true", "exclude_embeds": "true", "text_only": text_only}
    if supported:
        builder_module.check_extra_options("dummy-model", "", "", "fp16", provider, "", options)
    else:
        with pytest.raises(ValueError, match="vision composite or a CUDA Qwen3.5-family text_only export"):
            builder_module.check_extra_options("dummy-model", "", "", "fp16", provider, "", options)


@pytest.mark.parametrize("block_size", [8, 15])
def test_block_sizes_below_the_minimum_are_rejected(block_size):
    with pytest.raises(ValueError, match="paged_block_size must be a power of two and at least 16"):
        _check_extra_options({"use_paged_attention": "true", "paged_block_size": block_size})


@pytest.mark.parametrize("block_size", [48, 96, 192, 768])
def test_non_powers_of_two_are_rejected(block_size):
    # 768 is a multiple of 256, so the old rule let it through and the op rejected it at load.
    with pytest.raises(ValueError, match="paged_block_size must be a power of two and at least 16"):
        _check_extra_options({"use_paged_attention": "true", "paged_block_size": block_size})


@pytest.mark.parametrize("block_size", [0, -256])
def test_non_positive_block_sizes_are_rejected(block_size):
    with pytest.raises(ValueError, match="paged_block_size must be a positive integer"):
        _check_extra_options({"use_paged_attention": "true", "paged_block_size": block_size})


@pytest.mark.parametrize(("paged", "accepted"), [("true", True), ("false", False)])
def test_tree_verification_requires_paged_attention(paged, accepted):
    options = {"use_paged_attention": paged, "tree_verification": "true"}
    if accepted:
        _check_extra_options(options)
        assert options["tree_verification"] is True
    else:
        with pytest.raises(ValueError, match="tree_verification requires the CUDA EP and use_paged_attention=true"):
            _check_extra_options(options)
