# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ir = pytest.importorskip("onnx_ir")
pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "AutoConfig"):
    pytest.skip("transformers is not installed", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[3] / "src/python/py/models"))

import builder  # noqa: E402
from builders.florence2 import Florence2Model  # noqa: E402


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("encoder.onnx", "output paths must not overlap"),
        ("Encoder.ONNX", "output paths must not overlap"),
        ("vision_processing.json", "must be a .onnx basename"),
        ("genai_config.json", "must be a .onnx basename"),
        (r"subdir\decoder.onnx", "must be a .onnx basename"),
        ("C:decoder.onnx", "must be a .onnx basename"),
        ("bad?.onnx", "must be a .onnx basename"),
        ("CON.onnx", "must be a .onnx basename"),
    ],
)
def test_florence2_refuses_overlapping_artifacts(tmp_path, filename, message):
    model = Florence2Model.__new__(Florence2Model)
    model.filename = filename
    model.encoder = SimpleNamespace(filename="encoder.onnx")
    with pytest.raises(ValueError, match=message):
        model.save_model(tmp_path)
    with pytest.raises(ValueError, match=message):
        model.make_genai_config(None, {}, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("exclude_embeds", True),
        ("exclude_lm_head", True),
        ("prune_lm_head", True),
        ("include_hidden_states", True),
        ("aux_hidden_state_layers", "1,2"),
        ("embedding_quant_type", "int8"),
        ("num_hidden_layers", 0),
    ],
)
def test_florence2_refuses_unsupported_decoder_outputs_and_embeddings(tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        Florence2Model(None, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", tmp_path, {name: value})


def test_florence2_refuses_webgpu_graph_capture(tmp_path):
    with pytest.raises(ValueError, match="enable_webgpu_graph"):
        Florence2Model(None, ir.DataType.FLOAT, ir.DataType.FLOAT, "webgpu", tmp_path, {"enable_webgpu_graph": True})


def test_florence2_refuses_webgpu_fp16_with_fp32_io(tmp_path):
    with pytest.raises(ValueError, match="matching I/O and weight precision"):
        Florence2Model(None, ir.DataType.FLOAT, ir.DataType.FLOAT16, "webgpu", tmp_path, {"use_webgpu_fp32": True})


def test_florence2_refuses_a_different_visual_feature_order(tmp_path):
    config = SimpleNamespace(
        vision_config=SimpleNamespace(image_feature_source=["temporal_avg_pool", "spatial_avg_pool"]),
    )
    with pytest.raises(ValueError, match="spatial_avg_pool followed by temporal_avg_pool"):
        Florence2Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", tmp_path, {})


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"decoder_layers": 1}, "matching encoder and decoder layer and head counts"),
        ({"decoder_attention_heads": 1}, "matching encoder and decoder layer and head counts"),
        ({"tie_word_embeddings": False}, "requires a tied language model head"),
    ],
)
def test_florence2_refuses_unsupported_bart_layouts(tmp_path, override, message):
    text = {
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "tie_word_embeddings": True,
        **override,
    }
    config = SimpleNamespace(
        text_config=SimpleNamespace(**text),
        vision_config=SimpleNamespace(image_feature_source=["spatial_avg_pool", "temporal_avg_pool"]),
    )
    with pytest.raises(ValueError, match=message):
        Florence2Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", tmp_path, {})


def test_florence2_refuses_adapter_before_loading_tokenizer(monkeypatch, tmp_path):
    monkeypatch.setattr(
        builder.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(model_type="florence2")
    )
    with pytest.raises(ValueError, match="merge the adapter into the checkpoint first"):
        builder.get_hf_details(str(tmp_path), str(tmp_path), tmp_path, {"adapter_path": "adapter"})
    with pytest.raises(ValueError, match="merge the adapter into the checkpoint first"):
        Florence2Model(None, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", tmp_path, {"adapter_path": "adapter"})
