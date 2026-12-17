# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Generate a minimal 3-stage decoder-pipeline + LoRA adapter fixture for C++ unit tests."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


OUT_DIR = Path(__file__).resolve().parent
VOCAB_SIZE = 8
HIDDEN_SIZE = 8
WIDE_ROWS = 24  # 24 * 8 * sizeof(float32) = 768 bytes (> 512-byte metadata window).
LONG_LORA_NAME = "lora_long_" + ("x" * 550)  # 560 bytes (> 512-byte metadata window).


def _make_embeddings_model() -> onnx.ModelProto:
    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"])
    hidden_in = helper.make_tensor_value_info("hidden_in", TensorProto.FLOAT, ["batch", "seq", HIDDEN_SIZE])
    base_row = np.zeros((1, HIDDEN_SIZE), dtype=np.float32)
    base_row[0, 1] = 10.0
    table = np.tile(base_row, (VOCAB_SIZE, 1))
    embed_init = numpy_helper.from_array(table, name="embed_table")
    node = helper.make_node("Gather", ["embed_table", "input_ids"], ["hidden_in"], axis=0)
    graph = helper.make_graph([node], "embeddings", [input_ids], [hidden_in], [embed_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def _make_transformer_model(*, include_default_initializer: bool) -> onnx.ModelProto:
    inputs = [
        helper.make_tensor_value_info("hidden_in", TensorProto.FLOAT, ["batch", "seq", HIDDEN_SIZE]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "total_seq"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch", "seq"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, ["batch", 1, "past_seq", HIDDEN_SIZE]),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, ["batch", 1, "past_seq", HIDDEN_SIZE]),
        helper.make_tensor_value_info("lora_delta", TensorProto.FLOAT, [HIDDEN_SIZE]),
    ]
    if include_default_initializer:
        inputs.extend(
            [
                helper.make_tensor_value_info("lora_delta_2", TensorProto.FLOAT, [HIDDEN_SIZE]),
                helper.make_tensor_value_info(
                    "lora_wide", TensorProto.FLOAT, [WIDE_ROWS, HIDDEN_SIZE]
                ),
                helper.make_tensor_value_info(
                    LONG_LORA_NAME, TensorProto.FLOAT, [WIDE_ROWS, HIDDEN_SIZE]
                ),
            ]
        )
    outputs = [
        helper.make_tensor_value_info("hidden_out", TensorProto.FLOAT, ["batch", "seq", HIDDEN_SIZE]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, ["batch", 1, "total_seq", HIDDEN_SIZE]),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, ["batch", 1, "total_seq", HIDDEN_SIZE]),
    ]
    initializers = [
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_scalar"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="axis_1"),
    ]
    nodes = []
    if include_default_initializer:
        initializers.extend(
            [
                numpy_helper.from_array(np.array([0], dtype=np.int64), name="axis_0"),
                numpy_helper.from_array(np.zeros((HIDDEN_SIZE,), dtype=np.float32), name="lora_delta"),
                numpy_helper.from_array(np.zeros((HIDDEN_SIZE,), dtype=np.float32), name="lora_delta_2"),
                numpy_helper.from_array(np.zeros((WIDE_ROWS, HIDDEN_SIZE), dtype=np.float32), name="lora_wide"),
                numpy_helper.from_array(np.zeros((WIDE_ROWS, HIDDEN_SIZE), dtype=np.float32), name=LONG_LORA_NAME),
            ]
        )
        nodes.extend(
            [
                helper.make_node("ReduceSum", ["lora_wide", "axis_0"], ["lora_wide_sum"], keepdims=0),
                helper.make_node("ReduceSum", [LONG_LORA_NAME, "axis_0"], ["lora_long_sum"], keepdims=0),
                helper.make_node("Add", ["hidden_in", "lora_delta"], ["hidden_mid_0"]),
                helper.make_node("Add", ["hidden_mid_0", "lora_delta_2"], ["hidden_mid_1"]),
                helper.make_node("Add", ["hidden_mid_1", "lora_wide_sum"], ["hidden_mid_2"]),
                helper.make_node("Add", ["hidden_mid_2", "lora_long_sum"], ["hidden_out"]),
            ]
        )
    else:
        nodes.append(helper.make_node("Add", ["hidden_in", "lora_delta"], ["hidden_out"]))
    nodes.extend(
        [
            helper.make_node("Mul", ["hidden_out", "zero_scalar"], ["zero_kv_3d"]),
            helper.make_node("Unsqueeze", ["zero_kv_3d", "axis_1"], ["zero_kv_4d"]),
            helper.make_node("Concat", ["past_key_values.0.key", "zero_kv_4d"], ["present.0.key"], axis=2),
            helper.make_node("Concat", ["past_key_values.0.value", "zero_kv_4d"], ["present.0.value"], axis=2),
        ]
    )
    graph = helper.make_graph(nodes, "transformer", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def _make_lm_head_model(*, include_extra_inputs: bool = False) -> onnx.ModelProto:
    inputs = [helper.make_tensor_value_info("hidden_out", TensorProto.FLOAT, ["batch", "seq", HIDDEN_SIZE])]
    initializers = []
    nodes = []
    if include_extra_inputs:
        inputs.extend(
            [
                helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("onnx::Neg_67", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("onnx::Neg_68", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("custom_extra", TensorProto.FLOAT, [VOCAB_SIZE]),
                helper.make_tensor_value_info("unbound_graph_input", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("unrelated_optional_init", TensorProto.FLOAT, [1]),
            ]
        )
        initializers.extend(
            [
                numpy_helper.from_array(np.array([1], dtype=np.int64), name="one_i64"),
                numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="unrelated_optional_init"),
            ]
        )
        nodes.extend(
            [
                helper.make_node("Add", ["num_logits_to_keep", "onnx::Neg_67"], ["preset_sum_0"]),
                helper.make_node("Add", ["preset_sum_0", "onnx::Neg_68"], ["preset_sum"]),
                helper.make_node("Add", ["preset_sum", "one_i64"], ["preset_scale_i64"]),
                helper.make_node("Cast", ["preset_scale_i64"], ["preset_scale"], to=TensorProto.FLOAT),
                helper.make_node("Mul", ["custom_extra", "preset_scale"], ["scaled_custom"]),
                helper.make_node("Add", ["hidden_out", "scaled_custom"], ["logits_plus_custom"]),
                helper.make_node("Add", ["logits_plus_custom", "unrelated_optional_init"], ["logits"]),
            ]
        )
    else:
        nodes.append(helper.make_node("Identity", ["hidden_out"], ["logits"]))
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "seq", VOCAB_SIZE])
    graph = helper.make_graph(nodes, "lm_head", inputs, [logits], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def _export_adapter(path: Path, param_name: str, delta: list[float]) -> None:
    arr = np.array(delta, dtype=np.float32)
    ort_val = ort.OrtValue.ortvalue_from_numpy(arr)
    adapter = ort.AdapterFormat()
    adapter.set_adapter_version(1)
    adapter.set_model_version(1)
    adapter.set_parameters({param_name: ort_val})
    adapter.export_adapter(str(path))


def _export_multi_param_adapter(path: Path, params: dict[str, list[float]]) -> None:
    ort_params = {k: ort.OrtValue.ortvalue_from_numpy(np.array(v, dtype=np.float32)) for k, v in params.items()}
    adapter = ort.AdapterFormat()
    adapter.set_adapter_version(1)
    adapter.set_model_version(1)
    adapter.set_parameters(ort_params)
    adapter.export_adapter(str(path))


def main() -> None:
    onnx.save(_make_embeddings_model(), OUT_DIR / "embeds.onnx")
    onnx.save(_make_transformer_model(include_default_initializer=True), OUT_DIR / "transformer.onnx")
    onnx.save(_make_transformer_model(include_default_initializer=False), OUT_DIR / "transformer_undefaulted.onnx")
    onnx.save(_make_lm_head_model(), OUT_DIR / "lm_head.onnx")
    onnx.save(_make_lm_head_model(include_extra_inputs=True), OUT_DIR / "lm_head_with_extra_inputs.onnx")

    # Alone: [0, 10, 0, 20, 15, 0, 0, 0] -> token 3.
    # Alone: [0, 10, 25, 0, 15, 0, 0, 0] -> token 2.
    # Together: [0, 10, 25, 20, 30, 0, 0, 0] -> token 4 (requires both disjoint adapters active).
    _export_adapter(OUT_DIR / "adapter_token3.onnx_adapter", "lora_delta", [0.0, 0.0, 0.0, 20.0, 15.0, 0.0, 0.0, 0.0])
    _export_adapter(
        OUT_DIR / "adapter_token2.onnx_adapter", "lora_delta_2", [0.0, 0.0, 25.0, 0.0, 15.0, 0.0, 0.0, 0.0]
    )
    _export_multi_param_adapter(
        OUT_DIR / "adapter_both.onnx_adapter",
        {
            "lora_delta": [0.0, 0.0, 0.0, 20.0, 15.0, 0.0, 0.0, 0.0],
            "lora_delta_2": [0.0, 0.0, 25.0, 0.0, 15.0, 0.0, 0.0, 0.0],
        },
    )

    wide_param = np.zeros((WIDE_ROWS, HIDDEN_SIZE), dtype=np.float32)
    wide_param[0] = [0.0, 0.0, 0.0, 20.0, 15.0, 0.0, 0.0, 0.0]
    long_param = np.zeros((WIDE_ROWS, HIDDEN_SIZE), dtype=np.float32)
    long_param[0] = [0.0, 0.0, 25.0, 0.0, 15.0, 0.0, 0.0, 0.0]
    large_adapter = ort.AdapterFormat()
    large_adapter.set_adapter_version(1)
    large_adapter.set_model_version(1)
    large_adapter.set_parameters(
        {
            LONG_LORA_NAME: ort.OrtValue.ortvalue_from_numpy(long_param),
            "lora_wide": ort.OrtValue.ortvalue_from_numpy(wide_param),
        }
    )
    large_adapter.export_adapter(str(OUT_DIR / "adapter_large_metadata.onnx_adapter"))

    genai_config = {
        "model": {
            "type": "decoder-pipeline",
            "bos_token_id": 0,
            "eos_token_id": 0,
            "pad_token_id": 0,
            "vocab_size": VOCAB_SIZE,
            "context_length": 32,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "head_size": HIDDEN_SIZE,
                "hidden_size": HIDDEN_SIZE,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "inputs": {
                    "input_ids": "input_ids",
                    "attention_mask": "attention_mask",
                    "position_ids": "position_ids",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "pipeline": [
                    {
                        "embeddings": {
                            "filename": "embeds.onnx",
                            "inputs": ["input_ids"],
                            "outputs": ["hidden_in"],
                        }
                    },
                    {
                        "context": {
                            "filename": "transformer.onnx",
                            "inputs": [
                                "hidden_in",
                                "attention_mask",
                                "position_ids",
                                "past_key_values.0.key",
                                "past_key_values.0.value",
                            ],
                            "outputs": [
                                "hidden_out",
                                "present.0.key",
                                "present.0.value",
                            ],
                            "run_on_prompt": True,
                            "run_on_token_gen": False,
                        }
                    },
                    {
                        "iterator": {
                            "filename": "transformer.onnx",
                            "inputs": [
                                "hidden_in",
                                "attention_mask",
                                "position_ids",
                                "past_key_values.0.key",
                                "past_key_values.0.value",
                            ],
                            "outputs": [
                                "hidden_out",
                                "present.0.key",
                                "present.0.value",
                            ],
                            "run_on_prompt": False,
                            "run_on_token_gen": True,
                            "reset_session_idx": 1,
                        }
                    },
                    {
                        "lm_head": {
                            "filename": "lm_head.onnx",
                            "inputs": ["hidden_out"],
                            "outputs": ["logits"],
                            "is_lm_head": True,
                        }
                    },
                ],
            },
        },
        "search": {
            "do_sample": False,
            "max_length": 8,
            "num_beams": 1,
            "past_present_share_buffer": False,
            "top_k": 1,
        },
    }
    (OUT_DIR / "genai_config.json").write_text(
        json.dumps(genai_config, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
