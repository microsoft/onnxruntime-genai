# Derives LongRoPE-like decoders from tiny-qwen2-kv for tests of prefix caching and chunked prefill across the
# Phi3 short/long rotary switch. Each layer scales its keys and values by 256 when the selected context exceeds
# 4096 tokens, so KV written in the other regime changes the logits.
#   decoder.onnx          selects the regime from the attention-mask length, like older Phi3 exports.
#   decoder_explicit.onnx selects it from a scalar rope_context_length input declared in the model metadata.
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

here = Path(__file__).parent
original_context = 4096


def derive(explicit):
    model = onnx.load(here.parent / "tiny-qwen2-kv" / "decoder.onnx")
    graph = model.graph
    context = "total_sl_i64"
    if explicit:
        context = "rope_context_length"
        graph.input.append(helper.make_tensor_value_info(context, TensorProto.INT64, []))
        model.metadata_props.extend(
            [
                onnx.StringStringEntryProto(key="com.microsoft.genai.rope_context_length_input", value=context),
                onnx.StringStringEntryProto(
                    key="com.microsoft.genai.original_context_length", value=str(original_context)
                ),
            ]
        )
    graph.initializer.extend(
        [
            helper.make_tensor("rope_original_context", TensorProto.INT64, [], [original_context]),
            numpy_helper.from_array(np.array(256.0, np.float16), "rope_long_scale"),
            numpy_helper.from_array(np.array(1.0, np.float16), "rope_short_scale"),
        ]
    )
    regime = [
        helper.make_node("Greater", [context, "rope_original_context"], ["rope_is_long"]),
        helper.make_node("Where", ["rope_is_long", "rope_long_scale", "rope_short_scale"], ["rope_scale"]),
    ]
    nodes = []
    for node in graph.node:
        if node.op_type == "GroupQueryAttention":
            for index in (1, 2):
                scaled = node.input[index] + ".rope"
                nodes.append(helper.make_node("Mul", [node.input[index], "rope_scale"], [scaled]))
                node.input[index] = scaled
        nodes.append(node)
        if node.output[0] == "total_sl_i64":
            nodes.extend(regime)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, here / ("decoder_explicit.onnx" if explicit else "decoder.onnx"))


derive(False)
derive(True)
